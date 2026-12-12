# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterable
from dataclasses import fields

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_omni.config.stage_config import resolve_diffusion_stage_role
from vllm_omni.diffusion.attention.schedule import (
    InvalidAttentionScheduleError,
    resolve_request_attention_schedule,
    resolve_request_attention_sigma_schedule,
    stage_runs_denoising,
    validate_request_attention_schedules,
)
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.diffusion_kv.kv_connector import (
    KVTransferRegistrationError,
    commit_kv_load,
    native_prefetch_enabled,
    prepare_kv_requests,
    validate_kv_transfer_boundaries,
)
from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVCacheManager
from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVMetadata
from vllm_omni.diffusion.diffusion_kv.offload import (
    DiffusionKVOffloadCoordinator,
    DiffusionKVOffloadIndex,
    OffloadedKVPage,
)
from vllm_omni.diffusion.mixfusion.request import relax_step_batch_key
from vllm_omni.diffusion.registry import supports_mixfusion
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import (
    CachedRequestData,
    DiffusionRequestStatus,
    DiffusionSchedulerOutput,
    KVPrefetchJob,
    NewRequestData,
    RequestBatchSamplingParamsKey,
    SchedulerRequestState,
    StepBatchSamplingParamsKey,
    _AdmissionWaitDecision,
)
from vllm_omni.diffusion.utils.flow_matching import normalize_shift
from vllm_omni.diffusion.worker.utils import BaseRunnerOutput
from vllm_omni.distributed.omni_connectors.utils.kv_utils import per_sample_kv_count
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import absorb_attention_schedule_extra_args
from vllm_omni.lora.utils import build_lora_batch_key

logger = init_logger(__name__)

BatchSamplingParamsKey = StepBatchSamplingParamsKey | RequestBatchSamplingParamsKey

# LoRA identity and execution mode are request-owned rather than same-named
# sampling-param fields, and the attention schedule is resolved first, so
# they must be resolved separately from the bulk lookup.
_STEP_BATCH_SAMPLING_PARAMS_KEY_FIELD_NAMES = frozenset(field.name for field in fields(StepBatchSamplingParamsKey)) - {
    "attention_schedule",
    "attention_schedule_explicit",
    "attention_sigma_schedule",
    "condition_key",
    "lora_key",
    "use_step_execution",
    "mixfusion_key",
}


class BaseScheduler(ABC):
    """Shared queue/state bookkeeping for diffusion schedulers."""

    def __init__(self) -> None:
        self.od_config: OmniDiffusionConfig | None = None
        # Fail-safe default until initialize() resolves the pipeline class:
        # without the MixFusion capability, resolution must keep splitting the
        # batch key.
        self._mixfusion_supported: bool = False
        self._runs_denoising: bool = True
        self._request_states: dict[str, SchedulerRequestState] = {}
        self._step_id: int = 0
        self._waiting: deque[str] = deque()
        self._running: list[str] = []
        self._running_sampling_params_key: BatchSamplingParamsKey | None = None
        self._finished_req_ids: set[str] = set()
        self.max_num_running_reqs: int = 1
        self._prefetch_enabled: bool = False
        self._diffusion_kv_manager: DiffusionKVCacheManager | None = None
        self._kv_connector = None
        self._kv_transfer_request_ids: set[str] = set()
        self._kv_finished_request_ids: set[str] = set()
        self._kv_loading_request_ids: set[str] = set()
        self._kv_request_generations: dict[str, int] = {}
        self._kv_draining_requests: dict[str, SchedulerRequestState] = {}
        self._kv_offloading_requests: dict[str, SchedulerRequestState] = {}
        self._kv_offload_pins: dict[str, list] = {}
        self._kv_offload_targets: dict[str, tuple[OffloadedKVPage, ...]] = {}
        # Created by ``initialize`` only when page offload is enabled.  It owns
        # the off-device identity index and the host byte budget; the Engine
        # relays the byte movement, so this coordinator has no local transport.
        self._kv_offload_coordinator: DiffusionKVOffloadCoordinator | None = None
        self._kv_received_request_ids: set[str] = set()
        self._native_prefetch_enabled = False
        self._native_prefetch_request_id: str | None = None

    def initialize(
        self,
        od_config: OmniDiffusionConfig,
        *,
        kv_cache_config: KVCacheConfig | None = None,
        scheduler_block_size: int | None = None,
        hash_block_size: int | None = None,
        kv_vllm_config: VllmConfig | None = None,
    ) -> None:
        self.od_config = od_config
        self._mixfusion_supported = supports_mixfusion(od_config)
        # Fixed for the stage's lifetime; admission drops request schedules on a stage without denoising.
        stage_role = resolve_diffusion_stage_role(od_config.stage_role, od_config.model_stage)
        self._runs_denoising = stage_runs_denoising(od_config.model_class_name, stage_role.value)
        self._native_prefetch_enabled = native_prefetch_enabled(od_config)
        self._native_prefetch_request_id = None
        self._request_states.clear()
        self._step_id = 0
        self._waiting.clear()
        self._running.clear()
        self._running_sampling_params_key = None
        self._finished_req_ids.clear()
        self._reset_kv_transfer_state()
        if getattr(od_config, "enable_diffusion_kv_page_offload", False):
            # The budget is enforced by the Engine relay: the Scheduler plans
            # the discards and the Engine issues the Worker RPC.
            self._kv_offload_coordinator = DiffusionKVOffloadCoordinator(
                max_bytes=getattr(od_config, "diffusion_kv_offload_max_bytes", None)
            )
        else:
            self._kv_offload_coordinator = None
        max_num_seqs = od_config.max_num_seqs
        try:
            self.max_num_running_reqs = max(1, int(max_num_seqs))
        except (TypeError, ValueError):
            self.max_num_running_reqs = 1
        omni_kv = od_config.omni_kv_config or {}
        self._prefetch_enabled = bool(omni_kv.get("enable_kv_async_prefetch", False))
        diffusion_kv_enabled = od_config.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER
        if diffusion_kv_enabled:
            if kv_cache_config is None:
                raise ValueError("paged_scheduler Diffusion KV requires a native Scheduler KVCacheConfig")
            if scheduler_block_size is None or hash_block_size is None:
                raise ValueError("paged_scheduler Diffusion KV requires native scheduler/hash block sizes")
            if kv_vllm_config is None:
                raise ValueError("paged_scheduler Diffusion KV requires the native VllmConfig used for cache sizing")
            self._diffusion_kv_manager = DiffusionKVCacheManager(
                kv_cache_config,
                max_model_len=kv_vllm_config.model_config.max_model_len,
                scheduler_block_size=scheduler_block_size,
                hash_block_size=hash_block_size,
                max_in_flight_tokens=kv_vllm_config.max_in_flight_tokens,
                enable_prefix_caching=bool(getattr(kv_vllm_config.cache_config, "enable_prefix_caching", False)),
                prefix_caching_hash_algo=getattr(
                    kv_vllm_config.cache_config,
                    "prefix_caching_hash_algo",
                    "sha256",
                ),
            )
        else:
            if any(
                value is not None
                for value in (
                    kv_cache_config,
                    scheduler_block_size,
                    hash_block_size,
                    kv_vllm_config,
                )
            ):
                raise ValueError("dense_legacy Scheduler received unexpected Diffusion KV cache initialization state")
            self._diffusion_kv_manager = None
        from vllm_omni.diffusion.diffusion_kv.kv_connector import create_scheduler_kv_connector

        self._kv_connector = create_scheduler_kv_connector(od_config, kv_cache_config, kv_vllm_config)
        self._reset_scheduler_state()

    @property
    def kv_connector(self):
        """Upstream vLLM Scheduler-role connector, when configured."""

        return self._kv_connector

    def add_request(self, request: OmniDiffusionRequest) -> str:
        return self._add_request_with_request_id(request.request_id, request)

    def _add_request_with_request_id(self, request_id: str, request: OmniDiffusionRequest) -> str:
        extra_args = request.sampling_params.extra_args or {}
        for name in ("flow_shift", "audio_flow_shift", "timestep_shift", "timesteps_shift"):
            value = extra_args.get(name)
            if value is not None:
                try:
                    normalize_shift(value, name=name)
                except ValueError as exc:
                    raise OmniClientError(str(exc)) from exc
        try:
            # A schedule written into extra_args after construction reaches here unabsorbed on the
            # inline stage client, whose clone() does not re-run __post_init__; the subprocess client
            # rebuilds the params and absorbs it. Normalize here so topology cannot change the result.
            absorb_attention_schedule_extra_args(request.sampling_params)
            if not self._runs_denoising:
                request.sampling_params.attention_schedule = None
                request.sampling_params.attention_sigma_schedule = None
            validate_request_attention_schedules(
                request.sampling_params,
                self.od_config.diffusion_attention_schedule,
            )
        except (TypeError, ValueError) as exc:
            raise InvalidAttentionScheduleError(str(exc)) from exc
        if request_id in self._request_states or request_id in self._kv_draining_requests:
            raise ValueError(f"request_id {request_id!r} is already active.")
        if request_id in self._kv_offloading_requests:
            raise ValueError(f"request_id {request_id!r} is pending KV page offload.")
        state = self._make_request_state(request_id, request)
        state.queued_at = time.perf_counter()
        self._request_states[request_id] = state
        self._waiting.append(request_id)
        logger.debug("%s add_request: %s (waiting=%d)", self.__class__.__name__, request_id, len(self._waiting))
        return request_id

    def schedule(self) -> DiffusionSchedulerOutput:
        scheduled_new_reqs: list[NewRequestData] = []
        scheduled_cached_request_ids: list[str] = []

        # First, schedule the RUNNING request(s)
        for request_id in self._running:
            state = self._request_states.get(request_id)
            if state is not None and self._can_schedule_running(state):
                scheduled_cached_request_ids.append(request_id)

        # Second, schedule WAITING requests while capacity remains.
        deferred: list[str] = []
        waiting_budget = len(self._waiting)
        while self._waiting and waiting_budget and len(self._running) < self.max_num_running_reqs:
            waiting_budget -= 1
            request_id = self._waiting[0]
            state = self._request_states.get(request_id)
            if state is None:
                self._waiting.popleft()
                continue
            if not self._can_schedule_waiting(state):
                break

            diffusion_kv_metadata: DiffusionKVMetadata | None = None
            if self._diffusion_kv_manager is not None:
                already_reserved = self._diffusion_kv_manager.has_request(request_id)
                if already_reserved:
                    diffusion_kv_metadata = self._diffusion_kv_manager.get_metadata(request_id)
                else:
                    matched_tokens: list[int] = []
                    if self._kv_connector is not None:
                        for request in state.diffusion_kv_requests:
                            num_tokens, _ = self._kv_connector.get_num_new_matched_tokens(request, 0)
                            if num_tokens is None:
                                break
                            matched_tokens.append(num_tokens)
                        if len(matched_tokens) != len(state.diffusion_kv_requests):
                            deferred.append(self._waiting.popleft())
                            continue
                    try:
                        allocation = self._diffusion_kv_manager.reserve_request(
                            request_id,
                            state.diffusion_kv_requests,
                        )
                    except Exception as exc:
                        # Reservation rolls back on failure and has not yet
                        # handed any destination pages to the connector.
                        self._finish_requests(
                            {request_id: DiffusionRequestStatus.FINISHED_ERROR},
                            {request_id: str(exc)},
                        )
                        continue
                    if allocation is None:
                        break
                    # Check the lookup result before registering destination
                    # pages with the connector: deferred pages can be freed.
                    if not self._can_schedule_waiting(state):
                        self._diffusion_kv_manager.free_request(request_id)
                        break
                    diffusion_kv_metadata = allocation
                    self._kv_request_generations[request_id] = allocation.allocation_generation
                    if self._kv_connector is not None:
                        try:
                            transfer_ids = commit_kv_load(
                                self._kv_connector,
                                self._diffusion_kv_manager.native_manager,
                                state.diffusion_kv_requests,
                                matched_tokens,
                            )
                        except KVTransferRegistrationError as exc:
                            self._finish_requests(
                                {request_id: DiffusionRequestStatus.FINISHED_ERROR}, {request_id: str(exc)}
                            )
                            continue
                        # Other exceptions have no proven rollback. Keep pages
                        # allocated until the Engine shuts down the Workers.
                        self._kv_transfer_request_ids.update(transfer_ids)
                        if transfer_ids:
                            self._kv_loading_request_ids.add(request_id)
                        for sequence, request in zip(allocation.sequences, state.diffusion_kv_requests, strict=True):
                            sequence.num_computed_tokens = request.num_computed_tokens

            self._waiting.popleft()
            if request_id == self._native_prefetch_request_id:
                self._native_prefetch_request_id = None
            was_new_request = state.status == DiffusionRequestStatus.WAITING
            if not self._running:
                self._running_sampling_params_key = state.sampling_params_key
            state.status = DiffusionRequestStatus.RUNNING
            self._running.append(request_id)
            if was_new_request:
                state.req.scheduler_queue_wait_ms = max((time.perf_counter() - state.queued_at) * 1000.0, 0.0)
                scheduled_new_reqs.append(
                    NewRequestData.from_state(
                        state,
                        diffusion_kv_metadata=diffusion_kv_metadata,
                    )
                )
            else:
                scheduled_cached_request_ids.append(request_id)

        self._waiting.extendleft(reversed(deferred))

        # Expose the next waiting request (serial mode) so the runner can
        # prefetch its KV during this forward.  Skip a request without
        # kv_sender_info (would target the wrong sender under multi-replica) or
        # one already finished/aborted (would consume its sender buffer for
        # nothing).
        kv_prefetch_job: KVPrefetchJob | None = None
        if self._prefetch_enabled and self._waiting:
            nxt = self._request_states.get(self._waiting[0])
            if nxt is not None and not nxt.is_finished():
                sender_info = getattr(nxt.req, "kv_sender_info", None)
                # Per-sample KV is received in the forward, one transfer per sample.
                if sender_info and per_sample_kv_count(nxt.req.sampling_params) == 1:
                    kv_prefetch_job = {
                        "request_id": nxt.request_id,
                        "kv_sender_info": sender_info,
                    }

        scheduler_output = DiffusionSchedulerOutput(
            step_id=self._step_id,
            scheduled_new_reqs=scheduled_new_reqs,
            scheduled_cached_reqs=CachedRequestData(request_ids=scheduled_cached_request_ids),
            finished_req_ids=set(self._finished_req_ids),
            num_running_reqs=len(self._running),
            num_waiting_reqs=len(self._waiting),
            kv_prefetch_job=kv_prefetch_job,
            kv_finished_request_ids=set(self._kv_finished_request_ids),
        )
        if self._kv_connector is not None and (
            self._kv_transfer_request_ids or self._kv_finished_request_ids or self._kv_draining_requests
        ):
            scheduler_output.kv_connector_metadata = self._kv_connector.build_connector_meta(scheduler_output)
            scheduler_output.kv_transfer_request_ids = self._kv_transfer_request_ids
            self._kv_transfer_request_ids = set()
        if self._native_prefetch_enabled:
            scheduler_output.kv_required_request_ids = self._loading_sequence_ids(self._running)
            # Flush current-request metadata before staging B. Mooncake
            # batches ready requests from the same producer into one write;
            # combining A+B would make A's completion depend on B's bytes.
            self._try_native_prefetch()
            prefetch_finished_ids = self._kv_finished_request_ids - scheduler_output.kv_finished_request_ids
            if self._kv_transfer_request_ids or prefetch_finished_ids:
                scheduler_output.kv_prefetch_connector_metadata = self._kv_connector.build_connector_meta(
                    scheduler_output
                )
                scheduler_output.kv_prefetch_request_ids = self._kv_transfer_request_ids
                scheduler_output.kv_transfer_request_ids |= self._kv_transfer_request_ids
                self._kv_transfer_request_ids = set()
            scheduler_output.finished_req_ids.update(self._finished_req_ids)
            scheduler_output.kv_finished_request_ids.update(prefetch_finished_ids)
            scheduler_output.num_waiting_reqs = len(self._waiting)
        # Set after every registration of this cycle, prefetch included. The
        # diffusion Scheduler is a consumer (a delayed free raises), so receives
        # are its only in-flight transfers; without a connector none exist.
        scheduler_output.has_pending_kv_transfers = self._has_pending_kv_transfers()

        # update after schedule
        self._step_id += 1
        self._finished_req_ids.clear()
        self._kv_finished_request_ids.clear()
        return scheduler_output

    def _try_native_prefetch(self) -> None:
        if not self._running or not self._waiting or self._native_prefetch_request_id is not None:
            return
        request_id = self._waiting[0]
        state = self._request_states.get(request_id)
        if state is None or state.is_finished() or not state.diffusion_kv_requests:
            return
        manager = self._diffusion_kv_manager
        if manager.has_request(request_id):
            return
        matched_tokens = []
        for request in state.diffusion_kv_requests:
            params = request.kv_transfer_params or {}
            if (
                not params.get("do_remote_prefill")
                or not all(params.get(key) for key in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id"))
                or type(params.get("num_transfer_tokens")) is not int
                or params["num_transfer_tokens"] <= 0
            ):
                return
            num_tokens, _ = self._kv_connector.get_num_new_matched_tokens(request, 0)
            if num_tokens is None:
                return
            matched_tokens.append(num_tokens)
        try:
            validate_kv_transfer_boundaries(state.diffusion_kv_requests, matched_tokens)
        except KVTransferRegistrationError as exc:
            # Do not reserve B's pages for a transfer that cannot be registered.
            # Normal admission will report the request-scoped error later.
            logger.debug("Native KV prefetch skipped for %s: invalid boundary (%s)", request_id, exc)
            return
        # The manager atomically reserves all CFG rows, including capacity
        # needed when B eventually executes. B remains in WAITING.
        try:
            allocation = manager.reserve_request(request_id, state.diffusion_kv_requests)
        except Exception as exc:
            # reserve_request rolls back atomically. Normal admission will
            # surface B's error later; speculative allocation must not fail A.
            logger.debug("Native KV prefetch skipped for %s: reservation failed (%s)", request_id, exc)
            return
        if allocation is None:
            logger.debug("Native KV prefetch skipped for %s: insufficient blocks", request_id)
            return
        self._kv_request_generations[request_id] = allocation.allocation_generation
        try:
            transfer_ids = commit_kv_load(
                self._kv_connector, manager.native_manager, state.diffusion_kv_requests, matched_tokens
            )
        except KVTransferRegistrationError as exc:
            # Rollback may already notify the producer to release its pages.
            # B cannot retry that transfer ticket, but A can still proceed.
            self._finish_requests({request_id: DiffusionRequestStatus.FINISHED_ERROR}, {request_id: str(exc)})
            return
        self._kv_transfer_request_ids.update(transfer_ids)
        if transfer_ids:
            self._kv_loading_request_ids.add(request_id)
        for sequence, request in zip(allocation.sequences, state.diffusion_kv_requests, strict=True):
            sequence.num_computed_tokens = request.num_computed_tokens
        self._native_prefetch_request_id = request_id
        logger.debug("Native KV prefetch submitted for %s: %s", request_id, sorted(transfer_ids))

    def _loading_sequence_ids(self, request_ids: Iterable[str]) -> set[str]:
        sequence_ids: set[str] = set()
        for request_id in request_ids:
            if request_id not in self._kv_loading_request_ids:
                continue
            state = self._request_states.get(request_id) or self._kv_draining_requests.get(request_id)
            if state is not None:
                sequence_ids.update(request.request_id for request in state.diffusion_kv_requests)
        return sequence_ids

    def native_kv_poll_output(self, *, drain_request_ids: list[str] | None = None) -> DiffusionSchedulerOutput | None:
        """Poll after compute; cancellation/close may wait for selected loads."""
        if not self._native_prefetch_enabled or not self._kv_loading_request_ids:
            return None
        return DiffusionSchedulerOutput(
            step_id=self._step_id,
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            finished_req_ids=set(),
            num_running_reqs=len(self._running),
            num_waiting_reqs=len(self._waiting),
            kv_required_request_ids=self._loading_sequence_ids(drain_request_ids or []),
            kv_poll_only=True,
            has_pending_kv_transfers=self._has_pending_kv_transfers(),
        )

    def _has_pending_kv_transfers(self) -> bool:
        """Whether a registered receive still awaits acknowledgement by every rank."""
        return self._kv_connector is not None and bool(self._kv_loading_request_ids)

    @abstractmethod
    def update_from_output(self, sched_output: DiffusionSchedulerOutput, output: BaseRunnerOutput) -> set[str]:
        pass

    def has_requests(self) -> bool:
        return bool(
            self._waiting
            or self._running
            or self._kv_transfer_request_ids
            or self._kv_finished_request_ids
            or self._kv_draining_requests
        )

    def _can_schedule_running(self, state: SchedulerRequestState) -> bool:
        return True

    def get_execution_wait_timeout(self, now: float) -> float | None:
        """Seconds until runnable work: zero runs now, None waits for an event."""
        return 0.0

    def notify_interaction(self, request_id: str) -> None:
        """Observe an interaction only after all Workers accepted its RPC."""

    def update_kv_connector_output(self, output: KVConnectorOutput | None) -> None:
        if output is None:
            return
        assert self._kv_connector is not None
        self._kv_connector.update_connector_output(output)
        finished_ids = output.finished_recving or set()
        if not finished_ids:
            return
        for request_id in tuple(self._kv_loading_request_ids):
            state = self._request_states.get(request_id) or self._kv_draining_requests.get(request_id)
            if state is None:
                continue
            internal_ids = {request.request_id for request in state.diffusion_kv_requests}
            self._kv_received_request_ids.update(internal_ids.intersection(finished_ids))
            if internal_ids and internal_ids.issubset(self._kv_received_request_ids):
                self._kv_loading_request_ids.discard(request_id)
                self._kv_received_request_ids.difference_update(internal_ids)

    def fail_incomplete_kv_loads(self, transfer_ids: set[str]) -> set[str]:
        statuses = {}
        for request_id in self._kv_loading_request_ids:
            state = self._request_states.get(request_id)
            if state is not None and any(req.request_id in transfer_ids for req in state.diffusion_kv_requests):
                statuses[request_id] = DiffusionRequestStatus.FINISHED_ERROR
        return self._finish_requests(statuses, {rid: "Timed out receiving diffusion KV" for rid in statuses})

    def completed_kv_drains(self) -> set[str]:
        return self._kv_draining_requests.keys() - self._kv_loading_request_ids

    def release_kv_drains(self, request_ids: set[str]) -> None:
        """Called only after all ranks completed and Worker row cleanup succeeded."""
        for request_id in request_ids:
            if request_id in self._kv_loading_request_ids:
                raise RuntimeError("Cannot release diffusion pages before KV receive completes")
            state = self._kv_draining_requests[request_id]
            self._release_request_kv(state, state.status)
            del self._kv_draining_requests[request_id]
            if request_id not in self._request_states:
                self._kv_request_generations.pop(request_id, None)

    def _hold_request_for_offload(self, state: SchedulerRequestState, status: DiffusionRequestStatus) -> bool:
        """Intercept a FINISHED_COMPLETED+published request for page offload.

        This is the RFC #9192 phase-1 mount point.  Only the stable prefix of
        a *completed* request may leave the device, so the hold happens
        exactly where ``publish_request`` has already cached the prefix pages
        and ``free_request`` would hand them back to the pool.  The request
        and its pinned pages survive until the Engine's save RPC lands.

        Any hold failure falls back to the plain free path: offload must
        never turn a finished request into an error.
        """

        request_id = state.request_id
        if status is not DiffusionRequestStatus.FINISHED_COMPLETED:
            return False
        if self._diffusion_kv_manager is None or not self._diffusion_kv_manager.has_request(request_id):
            return False
        if not bool(getattr(self.od_config, "enable_diffusion_kv_page_offload", False)):
            return False
        targets = self._diffusion_kv_manager.get_publish_offload_targets(request_id)
        if not targets:
            return False
        pool = self._diffusion_kv_manager.native_manager.block_pool
        pinned = [pool.blocks[page.source_block_id] for page in targets]
        # Pin the published pages so no concurrent allocation can evict or
        # reuse them before the Worker finishes copying to the host.
        pool.touch(pinned)
        self._kv_offloading_requests[request_id] = state
        self._kv_offload_pins[request_id] = pinned
        # Resolve the identity once: the pins guarantee the block hashes cannot
        # move between the hold and the save, so the Engine RPC and the commit
        # describe the same pages.
        self._kv_offload_targets[request_id] = tuple(targets)
        return True

    def pending_kv_page_offloads(self) -> dict[str, tuple[OffloadedKVPage, ...]]:
        """Held completed requests with their offload targets.

        The Engine drives the Worker save RPC for these and reports back
        through :meth:`commit_kv_page_offload`.
        """

        if not self._kv_offloading_requests:
            return {}
        return {request_id: self._kv_offload_targets.get(request_id, ()) for request_id in self._kv_offloading_requests}

    def commit_kv_page_offload(self, request_id: str, sizes: dict[bytes, int]) -> None:
        """Track saved host pages, unpin, and free the held request."""

        state = self._kv_offloading_requests.pop(request_id, None)
        pins = self._kv_offload_pins.pop(request_id, [])
        targets = self._kv_offload_targets.pop(request_id, ())
        if state is None:
            raise KeyError(f"Diffusion KV request {request_id!r} is not held for page offload")
        manager = self._diffusion_kv_manager
        if manager is None:
            raise RuntimeError(f"Diffusion KV request {request_id!r} committed after KV teardown")
        coordinator = self._kv_offload_coordinator
        if targets:
            if coordinator is None:
                raise RuntimeError(
                    f"Diffusion KV request {request_id!r} committed with page offload disabled; "
                    "the off-device index would disagree with the Worker store"
                )
            # The Worker owns the bytes from here on, so the Scheduler must
            # record their identity; otherwise the host budget has nothing to
            # evict and the store grows for the life of the process.
            coordinator.commit_saved_pages(targets, sizes)
        # The Worker has the bytes, so the device pages go back to the pool.
        if pins:
            manager.native_manager.block_pool.free_blocks(pins)
        logger.info(
            "Offloaded %d Diffusion KV prefix page(s) of request %s (%d bytes); device blocks released",
            len(sizes),
            request_id,
            sum(sizes.values()),
        )
        self._release_request_kv(state, DiffusionRequestStatus.FINISHED_COMPLETED, allow_offload_hold=False)

    def plan_kv_page_discards(self) -> tuple[bytes, ...]:
        """Return host page keys to discard so the offload store fits its budget.

        The Engine discards them on every Worker and reports back through
        :meth:`confirm_kv_page_discards`; nothing leaves the index until the
        Worker confirms the payload is gone.
        """

        coordinator = self._kv_offload_coordinator
        if coordinator is None:
            return ()
        return coordinator.plan_budget_evictions()

    def confirm_kv_page_discards(self, keys: Iterable[bytes]) -> None:
        """Forget saved pages whose Worker payloads the Engine discarded."""

        coordinator = self._kv_offload_coordinator
        if coordinator is None:
            raise RuntimeError("Diffusion KV page offload is disabled; nothing can be discarded")
        coordinator.confirm_evictions(keys)

    @property
    def kv_offload_index(self) -> DiffusionKVOffloadIndex | None:
        """The Scheduler's index of off-device pages, or ``None`` when disabled."""

        coordinator = self._kv_offload_coordinator
        return None if coordinator is None else coordinator.index

    def abort_kv_page_offload(self, request_ids: Iterable[str]) -> None:
        """Release held requests without tracking any page.

        Called when the Engine's save RPC fails: the hold must never turn a
        finished request into an error, so the requests take the plain free
        path and the pinned pages return to the pool.
        """

        for request_id in request_ids:
            state = self._kv_offloading_requests.pop(request_id, None)
            pins = self._kv_offload_pins.pop(request_id, [])
            self._kv_offload_targets.pop(request_id, None)
            if state is None:
                continue
            manager = self._diffusion_kv_manager
            if manager is not None and pins:
                manager.native_manager.block_pool.free_blocks(pins)
            logger.info("Released Diffusion KV request %s on-device without tracking offloaded pages", request_id)
            self._release_request_kv(state, DiffusionRequestStatus.FINISHED_COMPLETED, allow_offload_hold=False)

    def num_waiting_requests(self) -> int:
        return len(self._waiting)

    def num_running_requests(self) -> int:
        return len(self._running)

    def pending_finished_request_ids(self) -> set[str]:
        """Finished requests whose state the engine has not consumed yet."""
        return {
            request_id
            for request_id in self._finished_req_ids
            if (state := self._request_states.get(request_id)) is not None and state.is_finished()
        }

    def get_admission_wait_decision(
        self,
        *,
        now: float,
        dp_concurrent: bool = False,
    ) -> _AdmissionWaitDecision:
        """Return the admission-delay policy for the next scheduling wave."""
        del now, dp_concurrent
        return _AdmissionWaitDecision(should_wait=False)

    def should_end_admission_wait(
        self,
        decision: _AdmissionWaitDecision,
        *,
        now: float,
        stable_since: float,
    ) -> bool:
        """Return whether an active admission delay should end."""
        del decision, now, stable_since
        return True

    def get_request_state(self, request_id: str) -> SchedulerRequestState | None:
        return self._request_states.get(request_id)

    def get_diffusion_kv_cleanup_targets(self, request_ids: list[str]) -> list[str | tuple[str, int]]:
        targets: list[str | tuple[str, int]] = []
        for request_id in request_ids:
            if request_id in self._kv_loading_request_ids:
                continue
            generation = self._kv_request_generations.get(request_id)
            if generation is not None:
                targets.append((request_id, generation))
            else:
                targets.append(request_id)
        return targets

    def pop_request_state(self, request_id: str) -> SchedulerRequestState | None:
        self._pop_extra_request_state(request_id)
        if request_id not in self._kv_draining_requests:
            self._kv_request_generations.pop(request_id, None)
        return self._request_states.pop(request_id, None)

    def preempt_request(self, request_id: str) -> bool:
        if request_id in self._kv_loading_request_ids:
            return False
        if request_id not in self._request_states:
            return False
        if request_id in self._running:
            self._running.remove(request_id)
            if not self._running:
                self._running_sampling_params_key = None
            self._waiting.appendleft(request_id)
            self._request_states[request_id].status = DiffusionRequestStatus.PREEMPTED
            return True
        return False

    def finish_requests(self, request_ids: str | list[str], status: DiffusionRequestStatus) -> None:
        assert DiffusionRequestStatus.is_finished(status)
        if isinstance(request_ids, str):
            request_ids = [request_ids]
        self._finish_requests({request_id: status for request_id in request_ids})

    def close(self) -> None:
        # Shutdown cannot wait for a Worker save: free every held request
        # through the plain path so the pool returns to a consistent state.
        self.abort_kv_page_offload(tuple(self._kv_offloading_requests))
        self._shutdown_diffusion_kv()
        self._request_states.clear()
        self._waiting.clear()
        self._running.clear()
        self._running_sampling_params_key = None
        self._finished_req_ids.clear()
        self._reset_scheduler_state()

    def _reset_kv_transfer_state(self) -> None:
        """Clear request bookkeeping for native KV transfers."""
        self._kv_transfer_request_ids.clear()
        self._kv_finished_request_ids.clear()
        self._kv_loading_request_ids.clear()
        self._kv_draining_requests.clear()
        self._kv_offloading_requests.clear()
        self._kv_offload_pins.clear()
        self._kv_offload_targets.clear()
        self._kv_offload_coordinator = None
        self._kv_received_request_ids.clear()
        self._kv_request_generations.clear()
        self._native_prefetch_request_id = None

    def _shutdown_diffusion_kv(self) -> None:
        """Stop transfers before releasing their cache and request state."""
        from vllm_omni.diffusion.diffusion_kv.kv_connector import shutdown_kv_connector

        shutdown_kv_connector(scheduler_connector=self._kv_connector)
        self._kv_connector = None
        if self._diffusion_kv_manager is not None:
            self._diffusion_kv_manager.close()
            self._diffusion_kv_manager = None
        self._reset_kv_transfer_state()

    def _finish_requests(
        self,
        statuses: dict[str, DiffusionRequestStatus],
        errors: dict[str, str | None] | None = None,
    ) -> set[str]:
        if not statuses:
            return set()

        finished_req_ids: set[str] = set()
        running_to_remove: set[str] = set()
        waiting_to_remove: set[str] = set()

        for request_id, status in statuses.items():
            assert DiffusionRequestStatus.is_finished(status)
            state = self._request_states.get(request_id)
            if state is None or state.is_finished():
                continue
            finished_req_ids.add(request_id)
            if request_id in self._running:
                running_to_remove.add(request_id)
            if request_id in self._waiting:
                waiting_to_remove.add(request_id)

        if running_to_remove:
            self._running = [request_id for request_id in self._running if request_id not in running_to_remove]
            if not self._running:
                self._running_sampling_params_key = None
        if waiting_to_remove:
            self._waiting = deque(request_id for request_id in self._waiting if request_id not in waiting_to_remove)

        for request_id in finished_req_ids:
            state = self._request_states[request_id]
            status = statuses[request_id]
            if request_id == self._native_prefetch_request_id:
                self._native_prefetch_request_id = None
            if request_id in self._kv_loading_request_ids:
                self._kv_draining_requests[request_id] = state
            else:
                self._release_request_kv(state, status)
            state.status = status
            if status == DiffusionRequestStatus.FINISHED_ERROR:
                state.error = None if errors is None else errors.get(request_id)
            else:
                state.error = None

        self._finished_req_ids |= finished_req_ids
        return finished_req_ids

    def _release_request_kv(
        self,
        state: SchedulerRequestState,
        status: DiffusionRequestStatus,
        *,
        allow_offload_hold: bool = True,
    ) -> None:
        if allow_offload_hold and self._hold_request_for_offload(state, status):
            return
        request_id = state.request_id
        if self._kv_connector is not None:
            for request in state.diffusion_kv_requests:
                request.status = (
                    RequestStatus.FINISHED_ABORTED
                    if status == DiffusionRequestStatus.FINISHED_ABORTED
                    else RequestStatus.FINISHED_STOPPED
                )
                if request.kv_transfer_params:
                    self._kv_finished_request_ids.add(request.request_id)
                block_ids = []
                if self._diffusion_kv_manager.has_request(request_id):
                    blocks = self._diffusion_kv_manager.native_manager.get_blocks(request.request_id)
                    block_ids = blocks.get_block_ids()[0]
                delay_free, _ = self._kv_connector.request_finished(request, block_ids)
                if delay_free:
                    raise RuntimeError("Diffusion consumer cannot release pages while KV transfer is active")
        if self._diffusion_kv_manager is not None:
            self._diffusion_kv_manager.free_request(request_id)

    def _finalize_update_from_output(
        self,
        sched_output: DiffusionSchedulerOutput,
        statuses: dict[str, DiffusionRequestStatus],
        errors: dict[str, str | None] | None = None,
    ) -> set[str]:
        # A scheduled request may be aborted after schedule() but before
        # update_from_output() processes the runner output. It is already
        # marked finished at that point, but we still need to surface its id
        # in this update so the engine can observe the terminal state.
        # Also surface admission failures recorded while schedule() built this
        # output. Older finished ids retained only for Worker cleanup have
        # already been popped by the Engine and are deliberately ignored, even
        # if a new, non-terminal request has since reused the same ID.
        if self._diffusion_kv_manager is not None:
            for request_id, status in statuses.items():
                if status == DiffusionRequestStatus.FINISHED_COMPLETED:
                    self._diffusion_kv_manager.publish_request(request_id)

        finished_req_ids = {
            request_id
            for request_id in sched_output.finished_req_ids
            if (state := self._request_states.get(request_id)) is not None and state.is_finished()
        }
        finished_req_ids |= {
            request_id
            for request_id in sched_output.scheduled_request_ids
            if request_id in self._finished_req_ids
            and (state := self._request_states.get(request_id)) is not None
            and state.is_finished()
        }
        finished_req_ids |= self._finish_requests(statuses, errors)
        return finished_req_ids

    def _reset_scheduler_state(self) -> None:
        """Reset subclass-owned state during initialize()/close()."""

    def _pop_extra_request_state(self, request_id: str) -> None:
        """Remove subclass-owned per-request state before popping request state."""

    def _make_request_state(self, request_id: str, request: OmniDiffusionRequest) -> SchedulerRequestState:
        kv_requests = request.diffusion_kv_requests or ()
        if self._diffusion_kv_manager is not None:
            self._reject_legacy_dense_kv(request)
            if not kv_requests:
                raise ValueError("paged_scheduler request preprocessing did not produce DiffusionKVRequest state")
        elif kv_requests:
            raise ValueError("dense_legacy request unexpectedly contains Scheduler Diffusion KV requests")

        kv_transfer_params = getattr(request, "kv_transfer_params", None)
        if kv_transfer_params is not None:
            prepare_kv_requests(kv_requests, kv_transfer_params)

        # DiffusionKVRequest objects are mutable Scheduler/native-KVCacheManager
        # state and must never ride the normal request payload to a Worker.
        request.diffusion_kv_requests = None
        return SchedulerRequestState(
            request_id=request_id,
            req=request,
            sampling_params_key=self._build_sampling_params_key(request),
            diffusion_kv_requests=kv_requests,
        )

    @staticmethod
    def _reject_legacy_dense_kv(request: OmniDiffusionRequest) -> None:
        """Keep dense injected KV out of the Scheduler-owned paged path."""

        populated_fields: list[str] = []
        for owner_name, owner in (
            ("request", request),
            ("sampling_params", request.sampling_params),
        ):
            for field_name, value in vars(owner).items():
                if value is not None and (field_name == "past_key_values" or field_name.endswith("_past_key_values")):
                    populated_fields.append(f"{owner_name}.{field_name}")
        if populated_fields:
            fields_text = ", ".join(sorted(populated_fields))
            raise ValueError(
                "paged_scheduler Diffusion KV does not accept legacy dense KV payloads; "
                f"clear these fields before admission: {fields_text}"
            )

    def _can_schedule_waiting(self, state: SchedulerRequestState) -> bool:
        if not self._running:
            return True

        current_key = self._current_sampling_params_key()
        return current_key is not None and current_key == state.sampling_params_key

    def _current_sampling_params_key(self) -> BatchSamplingParamsKey | None:
        if self._running_sampling_params_key is not None or not self._running:
            return self._running_sampling_params_key
        state = self._request_states.get(self._running[0])
        self._running_sampling_params_key = None if state is None else state.sampling_params_key
        return self._running_sampling_params_key

    def _build_sampling_params_key(
        self, request: OmniDiffusionRequest
    ) -> StepBatchSamplingParamsKey | RequestBatchSamplingParamsKey | None:  # return type loosened for subclassing
        """Build a step-batch compatibility key from sampling parameters."""
        sampling = request.sampling_params
        # LoRA identity is optional on sampling params (and on test stubs).
        lora_request = getattr(sampling, "lora_request", None)
        key_kwargs = {name: getattr(sampling, name) for name in _STEP_BATCH_SAMPLING_PARAMS_KEY_FIELD_NAMES}
        relaxed_key = relax_step_batch_key(request, key_kwargs, self.od_config, supported=self._mixfusion_supported)
        if relaxed_key is None:
            return None
        return StepBatchSamplingParamsKey(
            attention_schedule=resolve_request_attention_schedule(
                sampling, self.od_config.diffusion_attention_schedule
            ),
            attention_schedule_explicit=sampling.attention_schedule is not None,
            attention_sigma_schedule=resolve_request_attention_sigma_schedule(
                sampling, self.od_config.diffusion_attention_schedule
            ),
            condition_key=getattr(request, "batch_compatibility_key", None),
            lora_key=build_lora_batch_key(lora_request, getattr(sampling, "lora_scale", None)),
            use_step_execution=getattr(request, "use_step_execution", True),
            **relaxed_key,
        )


class SchedulerInterface(BaseScheduler):
    """Deprecated compatibility base for custom scheduler injection.

    Prefer subclassing :class:`BaseScheduler` directly. Subclassing this name
    still works but emits a :class:`DeprecationWarning`.
    """

    def __init_subclass__(cls, **kwargs) -> None:
        import warnings

        warnings.warn(
            "SchedulerInterface is deprecated; subclass BaseScheduler instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init_subclass__(**kwargs)
