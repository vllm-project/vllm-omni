# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unified stage-local runtime abstraction for vLLM-Omni."""

from __future__ import annotations

import asyncio
import math
import time as _time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
from blake3 import blake3
from vllm.logger import init_logger
from vllm.outputs import PoolingRequestOutput
from vllm.pooling_params import PoolingParams
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.output_processor import RequestState
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.metrics.stats import IterationStats

from vllm_omni.config.watermarking import ALGORITHM_KEY, WatermarkConfig
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    uses_full_payload_input_coordinator,
    uses_native_mrv2_data_plane,
)
from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.distributed.omni_connectors.utils.kv_utils import PER_SAMPLE_KV_CONFIG_KEY, per_sample_kv_request_id
from vllm_omni.distributed.omni_coordinator import (
    LoadBalancer,
    OmniCoordClientForHub,
    ReplicaInfo,
    ReplicaStatus,
)
from vllm_omni.distributed.omni_coordinator.load_balancer import Task
from vllm_omni.engine import (
    AdditionalInformationEntry,
    AdditionalInformationPayload,
    OmniEngineCoreOutput,
    OmniEngineCoreOutputs,
    PayloadSenderInfo,
)
from vllm_omni.engine.dit_load_state import DitLoadSnapshot
from vllm_omni.engine.messages import ReplicaDrainStatus, TextInputUpdate
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.engine.stage_client import (
    WEIGHT_TRANSFER_RPC_METHODS,
    DiffusionSubmitKwargs,
    StagePoolClient,
    StagePoolDiffusionClient,
    StagePoolLLMClient,
)
from vllm_omni.errors import OmniClientError, WeightUpdateUnavailableError
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniInteractionPrompt, OmniSamplingParams
from vllm_omni.metrics import (
    OmniPrometheusMetrics,
    count_audio_frames,
    count_image_pixels,
    count_tokens_from_outputs,
)
from vllm_omni.metrics import definitions as defs
from vllm_omni.metrics.stats import StageRequestStats as StageRequestMetrics
from vllm_omni.metrics.stats import StageStats
from vllm_omni.metrics.utils import (
    coerce_positive_int_scalar,
    extract_diffusion_scheduler_wait_ms,
    iter_mm_outputs,
    iter_request_output_items,
)
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.watermarking import WATERMARKER_REGISTRY, Watermarker
from vllm_omni.watermarking.metrics import WatermarkStatus, count_watermark_status
from vllm_omni.watermarking.utils import watermark_outputs

if TYPE_CHECKING:
    from vllm_omni.engine.orchestrator import OrchestratorRequestState

logger = init_logger(__name__)

#: Upper bound on remembered session -> replica bindings, evicting the least
#: recently routed one. Evicting a binding only costs the session its stickiness:
#: the next request is served cold on some replica, never failed.
MAX_SESSION_BINDINGS = 4096
#: Upper bound on remembered *lost* sessions. A lost-session record only exists to
#: reject a continuation whose history is gone (``allow_cold=False``) instead of
#: silently restarting it cold, so retiring the oldest record degrades that
#: rejection into a cold start rather than failing a live request. Without a
#: bound, sessions that are never continued would accumulate for the pool's
#: lifetime: they leave the live map when their replica dies and nothing else
#: retires them.
MAX_STALE_SESSIONS = 4096
#: Upper bound on remembered lost-session *ids* (no owner). This outlives
#: ``_stale_sessions`` so an aged-out id is still recognised as a lost session and
#: its continuation is still refused; without it the id would look brand new and
#: the fail-closed submit path would silently start it cold.
MAX_RETIRED_SESSIONS = 65536


def _session_fields(params: object) -> tuple[str | None, bool]:
    """Return session identity and reset from typed ticks or legacy fields."""
    extra = getattr(params, "extra_args", None)
    if not isinstance(extra, dict):
        return None, False
    tick = ARDiffusionTickRequest.from_extra_args(extra)
    if tick is not None:
        return tick.session_id, tick.reset
    value = extra.get("session_id")
    return (str(value) if value else None), bool(extra.get("reset", False))


def session_reset_requested(params: object) -> bool:
    """Whether the request asks to restart the session encoded in its params."""
    return _session_fields(params)[1]


def session_chunk_base_of(params: object) -> int:
    """Chunk the request continues from (0 for a fresh session).

    A non-zero base is the request's own statement that it is a continuation:
    it expects the pool to still hold that session's history. That claim can be
    checked even when the session's loss record has aged out, so the fail-closed
    submit path does not depend solely on how much the pool remembers.
    """
    extra = getattr(params, "extra_args", None)
    if not isinstance(extra, dict):
        return 0
    tick = ARDiffusionTickRequest.from_extra_args(extra)
    if tick is not None:
        return int(tick.chunk_index)
    return max(0, int(extra.get("chunk_base", 0) or 0))


def _remember_stale_session(stale: dict[str, int], retired: OrderedDict, session_id: str, replica_id: int) -> None:
    """Record a lost-session holder, keeping the memory bound and the rejection.

    ``stale`` keeps the full record (owner included) for the recent window, so a
    continuation is refused with a precise reason. Retiring an owner from it must
    not also retire the *fact* that this id once existed: without that, an
    aged-out id looks brand new, ``allow_cold=False`` returns instead of raising,
    and the non-reset submit path picks a fresh replica -- silently converting a
    fail-closed continuation into a cold start.

    ``retired`` therefore keeps only the ids, in the same bounded window, so the
    rejection survives while the owner detail does not.
    """
    stale.pop(session_id, None)
    stale[session_id] = replica_id
    retired.pop(session_id, None)
    retired[session_id] = None
    while len(stale) > MAX_STALE_SESSIONS:
        stale.pop(next(iter(stale)), None)
    while len(retired) > MAX_RETIRED_SESSIONS:
        retired.popitem(last=False)


def session_id_of(params: object) -> str | None:
    """Session identity a request carries, if any.

    A session's KV lives on one replica, so its follow-up requests have to reach
    that replica. The identity travels in the sampling params' ``extra_args``
    because that is what the model-facing layers already read.
    """
    return _session_fields(params)[0]


class StageUnavailableError(RuntimeError):
    """Raised when dispatch cannot reach a live replica of a stage.

    Deliberately a ``RuntimeError`` subclass (not ``EngineDeadError``): no
    engine died at the raise site — the stage's replica set is empty or the
    chosen slot was evicted, which is a routing/capacity condition and, in
    distributed mode, recoverable. Dispatch guards catch exactly this type so
    unrelated ``RuntimeError``s keep failing fast, and existing
    ``EngineDeadError`` handlers (teardown-on-dead, poll-path eviction) are
    not silently enrolled.
    """


@dataclass
class _ReplicaMetrics:
    """Per-replica metrics accumulators owned by a stage pool."""

    batch_seq: int = 0
    agg_total_tokens: int = 0
    agg_total_gen_time_ms: float = 0.0


def _set_sample_global_request_id(request: Any, sample_request_id: str) -> None:
    """Give one sample of an ``n > 1`` request its own ``global_request_id``.

    The AR runners send a finished request's KV under its ``global_request_id``,
    so each sample's KV arrives under its own key. The request's other
    additional information is shared, not copied.
    """
    if not hasattr(request, "additional_information"):
        return  # a plain EngineCoreRequest: the runner keys its KV by the engine request id
    entries = dict(request.additional_information.entries) if request.additional_information else {}
    entries["global_request_id"] = AdditionalInformationEntry(list_data=[sample_request_id])
    request.additional_information = AdditionalInformationPayload(entries=entries)


class StagePool:
    """Replicas of one logical stage + per-stage routing (LB + affinity).

    The pool owns the head-side stage clients for one logical stage. It also
    absorbs the per-stage dispatch responsibility (load balancing, affinity
    tracking, bounded-wait pick) that used to live in a separate
    ``StageDispatcher`` class — see the design doc for the rationale.

    In distributed mode (when an :class:`OmniCoordClientForHub` and a
    :class:`LoadBalancer` are injected via :meth:`attach_hub` /
    :meth:`attach_load_balancer`), :meth:`pick` consults the hub's cached
    replica list and routes via the load balancer, sticking subsequent calls
    for the same ``request_id`` to the same replica.

    In non-distributed mode (no hub attached), :meth:`pick` falls back to the
    legacy ``select_replica_id`` round-robin path so the multi-stage
    in-process invocation is unchanged.

    Dynamic replica membership: when a remote replica is added or removed
    (driven by :class:`Orchestrator` via :meth:`add_client` /
    :meth:`remove_client`), the pool keeps stable integer ``replica_id``s by
    storing clients in a list whose entries can be ``None`` after a removal.
    Iteration callers should use :meth:`live_replica_ids` rather than
    ``range(pool.num_replicas)`` to skip the gaps.
    """

    _watermarker_registry: ClassVar[Mapping[str, Mapping[str, type[Watermarker]]]] = WATERMARKER_REGISTRY

    @classmethod
    def initialize_watermarkers(
        cls,
        final_output_type: str | None,
        watermark_config: WatermarkConfig | None,
    ) -> dict[str, Watermarker]:
        """Construct configured watermarkers for a logical stage."""
        watermarkers: dict[str, Watermarker] = {}

        if watermark_config is None:
            return watermarkers

        for modality, watermarker_types in cls._watermarker_registry.items():
            config = watermark_config.modalities.get(modality)
            if config is not None and modality == final_output_type:
                # Algorithm already validated by WatermarkConfig, no need to do it again here
                watermarkers[modality] = watermarker_types[cast(str, config[ALGORITHM_KEY])]()
                logger.info("Initialized watermarker for modality %s", modality)
        return watermarkers

    DISPATCH_WAIT_TIMEOUT_S: float = 10.0
    DISPATCH_RETRY_INTERVAL_S: float = 0.1
    # A replica that dies mid-release never answers; without a bound its background release never finishes.
    RELEASE_RPC_TIMEOUT_S: float = 5.0
    # Only these EngineCore helpers may skip collective_rpc_async. A generic
    # ``{method}_async`` on AsyncMPClient must not silently drop timeout.
    _CACHE_RESET_METHODS = frozenset({"reset_prefix_cache", "reset_encoder_cache", "reset_mm_cache"})
    # Helpers whose argument is a typed object instead of a scalar. They cannot
    # ride the generic ``collective_rpc`` path: the msgpack codec decodes a
    # nested dataclass (``LoRARequest``) back as a plain list, so the worker
    # fails on ``lora_request.lora_int_id``. Each one is dispatched through its
    # typed ``{method}_async`` client helper instead.
    _TYPED_ARG_ASYNC_METHODS = frozenset({"add_lora"})
    _ENGINE_CORE_CONTROL_ASYNC_METHODS = frozenset(
        {
            "pause_scheduler",
            "resume_scheduler",
            "sleep",
            "release_kv_cache_memory",
            "wake_up",
            "reset_prefix_cache",
            "reset_encoder_cache",
            "reset_mm_cache",
        }
    )
    _DIT_LOAD_PUSH_TIMEOUT_S: float = 0.5
    _MAX_REFERENCE_HASH_BYTES: int = 2 * 1024 * 1024

    def __init__(
        self,
        stage_id: int,
        clients: StagePoolClient | Sequence[StagePoolClient | None],
        *,
        output_processor: Any = None,
        stage_vllm_config: Any = None,
        watermarkers: Mapping[str, Watermarker] | None = None,
        strict_watermarking: bool = False,
        first_frame_codec_stage_id: int | None = None,
        prom_metrics: OmniPrometheusMetrics | None = None,
    ) -> None:
        self.stage_id = stage_id
        self.first_frame_codec_stage_id = first_frame_codec_stage_id
        # A slot is empty after a startup failure or dynamic removal. Keep its
        # index reserved so routing and metrics use the original replica IDs.
        # Distributed heads can also start with no slots and add clients later.
        self.clients: list[StagePoolClient | None] = list(clients) if isinstance(clients, Sequence) else [clients]
        self._output_processor = output_processor
        self._stage_vllm_config = stage_vllm_config
        self.collect_stage_metrics = True
        model_config = getattr(stage_vllm_config, "model_config", None)
        self._has_native_mrv2_data_plane = uses_native_mrv2_data_plane(model_config)
        # Per-replica release batching: ids waiting for the replica's next RPC
        # and the task sending them (also the strong reference keeping it alive).
        self._pending_releases: dict[int, dict[str, None]] = {}
        self._release_flushers: dict[int, asyncio.Task[None]] = {}

        # Metrics and watermarking
        self._prom_metrics = prom_metrics
        self._watermarkers = watermarkers if watermarkers is not None else {}
        self._strict_watermarking = strict_watermarking
        self._watermark_lock = asyncio.Lock()
        # Ensure watermarking statuses are initialized the modalities this stage watermarks
        if prom_metrics is not None:
            for modality in self._watermarkers:
                for status in WatermarkStatus:
                    prom_metrics.get_request_watermark_status_counter(modality, status.value)

        self._next_replica_id = 0
        options = getattr(stage_vllm_config, "additional_config", None)
        if not isinstance(options, Mapping):
            options = {}
        routing_policy = options.get("replica_routing_policy")
        self._balance_talker_replicas = stage_id == 1 and (
            routing_policy in ("alternate", "half")
            or (routing_policy is None and options.get("minicpmo_talker_replica_route") == "half")
        )
        # The legacy vocoder spelling predates replica_routing_policy. Every value
        # it ever carried was a vocoder policy, so it stays a fallback for both
        # the load-balanced and the reference routes. Resolved after the talker
        # decision above, which owns the stage-1 spelling.
        if routing_policy is None:
            routing_policy = options.get("minicpmo_vocoder_replica_route")
        self._route_code2wav_by_load = stage_id == 2 and routing_policy == "adaptive_secondary"
        self.route_by_reference = stage_id == 2 and routing_policy == "reference"
        self._next_reference_replica = 0
        self._used_reference_replicas: set[int] = set()
        self._reference_replicas: OrderedDict[bytes, int] = OrderedDict()
        self._code2wav_primary_weight = 1.8
        self._code2wav_secondary_limit = 20
        if self._route_code2wav_by_load:
            weight = options.get(
                "code2wav_primary_weight",
                options.get("minicpmo_vocoder_primary_weight", self._code2wav_primary_weight),
            )
            limit = options.get(
                "code2wav_secondary_max_inflight",
                options.get("minicpmo_vocoder_secondary_limit", self._code2wav_secondary_limit),
            )
            if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
                raise ValueError("code2wav_primary_weight must be a finite positive number")
            if type(limit) is not int or limit <= 0:
                raise ValueError("code2wav_secondary_max_inflight must be a positive integer")
            self._code2wav_primary_weight = weight
            self._code2wav_secondary_limit = limit
        self._talker_route_cursor = 0
        self._code2wav_route_cursor = 0
        self._request_bindings: dict[str, int] = {}
        # Session -> replica. Round-robin would scatter a session's follow-up
        # requests across replicas that do not hold its state. This pool is the
        # single owner of the binding: the ordered map carries the live holder
        # (insertion order is the LRU), and ``_stale_sessions`` records sessions
        # that lost their holder so a cold restart stays visible.
        self._session_bindings: dict[str, int] = {}
        self._stale_sessions: dict[str, int] = {}
        # Ids whose owner record has aged out of ``_stale_sessions``. Ordering is
        # the same LRU, the value carries no state.
        self._retired_sessions: OrderedDict[str, None] = OrderedDict()
        # The orchestrator records caller-selected replicas before admission,
        # but they are not active affinities until submission. Keeping the
        # intent separate prevents membership cleanup from reporting a
        # pre-admission request as a running request whose replica disappeared.
        self._requested_replica_ids: dict[str, int] = {}
        self._unavailable_replicas: set[int] = set()
        self._draining_replicas: set[int] = set()
        # Invoked whenever the replica set changes, so the event-driven loop can
        # re-bind its readers without waiting for a tick. Must be thread-safe.
        self.membership_listener: Callable[[], None] | None = None
        self._replica_metrics: list[_ReplicaMetrics] = [_ReplicaMetrics() for _ in self.clients]
        self._output_timestamps_by_request: dict[str, list[float]] = {}
        self._non_empty_first_output_timestamps_by_request: dict[str, float] = {}
        self._audio_frames_by_request: dict[str, int] = {}
        self._audio_sample_rate_by_request: dict[str, int] = {}
        # Run requests' stage payloads that came back on the stage output instead of a connector.
        self._stage_payloads: dict[str, bytes] = {}
        # Tracks which requests should apply watermarking
        self._request_watermarking: dict[str, bool] = {}
        # Tracks successes / failures for the current counting period. No entry implies no media.
        self._watermark_results: dict[str, WatermarkStatus] = {}

        # Distributed-mode stable IDs. Address mappings survive client removal
        # so reattaching the same address restores its previous slot.
        self._addr_to_replica_id: dict[str, int] = {}
        self._replica_id_to_addr: dict[int, str] = {}
        for replica_id, client in enumerate(self.clients):
            if client is not None:
                addr = self._client_input_addr(client)
                if addr is not None:
                    self._set_replica_address(replica_id, addr)

        # Distributed-mode dispatch hooks (injected by Orchestrator on bring-up).
        self._hub: OmniCoordClientForHub | None = None
        self._lb: LoadBalancer | None = None
        # ``request_id`` → ``input_addr`` affinity (distributed mode only).
        # Kept separate from the legacy ``_request_bindings`` so the two
        # binding shapes do not collide.
        self._affinity: dict[str, str] = {}
        # An owner may restart a pipeline suffix while keeping its logical
        # request open. Each physical admission then has its own worker and
        # connector namespace, independent of the stable replica binding.
        self._worker_request_ids: dict[str, str] = {}

    # ---- Stage-level properties ----

    @property
    def num_replicas(self) -> int:
        """Total slot count, including ``None`` holes from removed replicas.

        Use :meth:`live_replica_ids` to iterate only live entries.
        """
        return len(self.clients)

    @property
    def live_num_replicas(self) -> int:
        """Number of currently live (non-None) replicas in this pool."""
        return sum(1 for c in self.clients if c is not None)

    def live_replica_ids(self) -> list[int]:
        """Return the indices of currently live replicas in this pool."""
        return [i for i, c in enumerate(self.clients) if c is not None]

    @property
    def stage_type(self) -> str | None:
        client = self.stage_client
        return None if client is None else client.stage_type

    @property
    def per_sample_kv(self) -> bool:
        """Whether each sample of an ``n > 1`` request sends its own KV (``omni_kv_config["per_sample_kv"]``)."""
        omni_kv_config = getattr(getattr(self._stage_vllm_config, "model_config", None), "omni_kv_config", None)
        return isinstance(omni_kv_config, dict) and bool(omni_kv_config.get(PER_SAMPLE_KV_CONFIG_KEY))

    @property
    def final_output(self) -> bool:
        client = self.stage_client
        return False if client is None else bool(client.final_output)

    @property
    def stage_client(self) -> StagePoolClient | None:
        for client in self.clients:
            if client is not None:
                return client
        return None

    @property
    def llm_stage_client(self) -> StagePoolLLMClient:
        return cast(StagePoolLLMClient, self.stage_client)

    @property
    def stage_vllm_config(self) -> Any:
        return self._stage_vllm_config

    @property
    def takes_full_payload_input(self) -> bool:
        """Whether this stage receives each request's input as one full payload from the previous stage."""
        # Diffusion stages have no vllm config.
        return self._stage_vllm_config is not None and uses_full_payload_input_coordinator(
            self._stage_vllm_config.model_config
        )

    @property
    def output_processor(self) -> Any:
        return self._output_processor

    @property
    def is_distributed(self) -> bool:
        """True iff a hub has been attached (i.e. running in head-distributed mode)."""
        return self._hub is not None

    # ---- Distributed-mode dispatch hooks ----

    def attach_hub(self, hub: OmniCoordClientForHub | None) -> None:
        """Inject the shared :class:`OmniCoordClientForHub`.

        Called once by :class:`Orchestrator` after the hub is constructed.
        ``hub=None`` keeps the pool in legacy mode (no behavior change).
        """
        self._hub = hub

    def attach_load_balancer(self, lb: LoadBalancer | None) -> None:
        """Inject the per-pool :class:`LoadBalancer` for distributed-mode pick."""
        self._lb = lb

    # ---- Dynamic membership (distributed mode) ----

    @staticmethod
    def _client_input_addr(client: Any) -> str | None:
        """Return the input ZMQ address advertised by ``client`` if any.

        LLM clients expose ``client_addresses["input_address"]``; diffusion
        clients expose ``request_address``. Both are stable strings used by
        :class:`OmniCoordinator` to key replicas.
        """
        request_address = getattr(client, "request_address", None)
        if isinstance(request_address, str) and request_address:
            return request_address
        addrs = getattr(client, "client_addresses", None)
        if isinstance(addrs, dict):
            addr = addrs.get("input_address")
            if isinstance(addr, str) and addr:
                return addr
        return None

    def _notify_membership_changed(self) -> None:
        listener = self.membership_listener
        if listener is not None:
            listener()

    def _set_replica_address(self, replica_id: int, input_addr: str) -> None:
        """Update the stable replica/address bijection in both directions."""
        previous_replica_id = self._addr_to_replica_id.get(input_addr)
        if previous_replica_id is not None and previous_replica_id != replica_id:
            self._replica_id_to_addr.pop(previous_replica_id, None)

        previous_addr = self._replica_id_to_addr.get(replica_id)
        if previous_addr is not None and previous_addr != input_addr:
            self._addr_to_replica_id.pop(previous_addr, None)

        self._addr_to_replica_id[input_addr] = replica_id
        self._replica_id_to_addr[replica_id] = input_addr

    def validate_client_address(self, input_addr: str, replica_id: int | None) -> int | None:
        """Check a proposed attachment without displacing the current worker."""
        if not input_addr:
            raise ValueError("input_addr must be a non-empty string")
        if replica_id is not None and replica_id < 0:
            raise ValueError("replica_id must be non-negative")

        existing = self._addr_to_replica_id.get(input_addr)
        if replica_id is not None and existing is not None and existing != replica_id:
            raise ValueError(
                f"input address {input_addr!r} is already assigned to replica {existing}, not {replica_id}"
            )
        return existing

    def add_client(self, input_addr: str, client: Any, *, replica_id: int | None = None) -> int:
        """Register a head-side client for ``input_addr``.

        Returns the assigned ``replica_id`` (index into :attr:`clients`).
        A coordinator-provided ``replica_id`` restores that exact slot after
        unregister/re-register. Without one, a known address keeps its slot
        and a new address takes the first vacant slot.
        """
        existing = self.validate_client_address(input_addr, replica_id)
        if replica_id is None:
            replica_id = existing
        if replica_id is None:
            replica_id = next(
                (index for index, existing_client in enumerate(self.clients) if existing_client is None),
                len(self.clients),
            )

        while len(self.clients) <= replica_id:
            self.clients.append(None)
            self._replica_metrics.append(_ReplicaMetrics())
        self.clients[replica_id] = client
        self._set_replica_address(replica_id, input_addr)
        self._unavailable_replicas.discard(replica_id)
        self._draining_replicas.discard(replica_id)
        self._notify_membership_changed()
        return replica_id

    def remove_client(self, input_addr: str) -> Any | None:
        """Remove the client at ``input_addr``. Returns the removed client or ``None``.

        Slot is marked ``None`` to preserve indices for outstanding bindings.
        """
        replica_id = self._addr_to_replica_id.get(input_addr)
        if replica_id is None:
            return None
        client = self.clients[replica_id]
        self.clients[replica_id] = None
        self._notify_membership_changed()
        return client

    def get_client_by_addr(self, input_addr: str) -> Any | None:
        """Return the live client for ``input_addr`` if present."""
        replica_id = self._addr_to_replica_id.get(input_addr)
        if replica_id is None:
            return None
        return self.clients[replica_id]

    def get_replica_id_by_addr(self, input_addr: str) -> int | None:
        """Return the stable replica_id for ``input_addr`` if registered."""
        return self._addr_to_replica_id.get(input_addr)

    # ---- Per-request distributed dispatch ----

    async def pick(
        self,
        request_id: str,
        task: Task | None = None,
        *,
        affinity_request_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Return a replica id for ``request_id``.

        In distributed mode: consults the hub for UP replicas, runs the load
        balancer, and records affinity so future picks for the same
        ``request_id`` return the same replica. Bounded wait up to
        ``DISPATCH_WAIT_TIMEOUT_S`` when no UP replica is currently usable. Fails
        at once when the UP replicas are all draining: this wait holds up the
        orchestrator's request queue, and with it the undrain that would end it.

        In non-distributed (legacy) mode: delegates to
        :meth:`select_replica_id`.
        """
        if self._hub is None or self._lb is None:
            return self.select_replica_id(request_id, affinity_request_id=affinity_request_id, session_id=session_id)

        # 0. Sticky by session: its history lives on exactly one replica.
        if session_id is not None:
            holder = self._session_holder(session_id)
            if holder is not None:
                return self._sync_session_route(request_id, holder)

        # 1. Sticky: previously bound and still serviceable?
        bound_addr = self._affinity.get(request_id)
        if bound_addr is not None:
            replica_id = self._serviceable_replica_id_for_addr(bound_addr)
            if replica_id is not None:
                return replica_id
            # Bound replica is gone or DOWN — fall through to re-select.
            self._affinity.pop(request_id, None)

        # 2. Inherited affinity (CFG companion sharing a parent request_id).
        if affinity_request_id is not None:
            parent_addr = self._affinity.get(affinity_request_id)
            if parent_addr is not None:
                replica_id = self._serviceable_replica_id_for_addr(parent_addr)
                if replica_id is not None:
                    self._affinity[request_id] = parent_addr
                    return replica_id

        # 3. Fresh pick: poll hub + LB with bounded wait.
        task = task or Task(request_id=request_id)
        deadline = _time.monotonic() + self.DISPATCH_WAIT_TIMEOUT_S
        while True:
            serviceable = self._collect_serviceable_replicas(include_draining=True)
            candidates = [(rep, rid) for rep, rid in serviceable if rid not in self._draining_replicas]
            if candidates:
                preferred = self._select_talker_replica([rid for _, rid in candidates])
                lb_idx = (
                    self._lb.select(task, [rep for rep, _ in candidates])
                    if preferred is None
                    else next(i for i, (_, rid) in enumerate(candidates) if rid == preferred)
                )
                replica_info, replica_id = candidates[lb_idx]
                self._affinity[request_id] = replica_info.input_addr
                if session_id is not None:
                    self._bind_session(session_id, replica_id)
                return replica_id

            if serviceable:
                raise StageUnavailableError(f"every UP replica of stage {self.stage_id} is draining")

            now = _time.monotonic()
            if now >= deadline:
                raise StageUnavailableError(
                    f"no UP replica for stage {self.stage_id} after {self.DISPATCH_WAIT_TIMEOUT_S:.1f}s"
                )
            await asyncio.sleep(min(self.DISPATCH_RETRY_INTERVAL_S, deadline - now))

    def preselect_replica_id(
        self,
        request_id: str,
        task: Task | None = None,
        *,
        affinity_request_id: str | None = None,
        session_id: str | None = None,
    ) -> int | None:
        """Synchronously pick and bind a replica before request preprocessing.

        The main-thread input preprocessing path cannot await :meth:`pick`, but
        multimodal cache UUID scoping needs to know the same replica that
        :meth:`submit_initial` will later use. In distributed mode this checks
        the hub's cached replica snapshot once and records the selected input
        address in ``_affinity`` so the async submit path reuses the route. If
        no replica is currently serviceable, return ``None`` and let the async
        submit-time router wait without blocking the caller. A drain can start on
        the orchestrator's thread between the choice and the binding, so a new
        binding to a draining replica is dropped and chosen again.
        """
        requested_replica_id = self._requested_replica_ids.get(request_id)
        if requested_replica_id is not None:
            self._validate_requested_replica(requested_replica_id)
            if session_id is not None:
                # A caller pin and a session binding are two statements about where
                # the state lives. Reconcile them instead of keeping two ledgers: a
                # pin that contradicts the holder is refused, otherwise the pin
                # becomes the session's replica.
                holder = self.session_replica_id(session_id, allow_cold=False)
                if holder is not None and holder != requested_replica_id:
                    raise StageUnavailableError(
                        f"stage {self.stage_id} request {request_id!r} pinned replica {requested_replica_id}, "
                        f"but session {session_id!r} is held by replica {holder}"
                    )
                self._bind_session(session_id, requested_replica_id)
            return requested_replica_id

        if session_id is not None:
            holder = self._session_holder(session_id)
            if holder is not None:
                return self._sync_session_route(request_id, holder)

        if self._hub is None or self._lb is None:
            return self.select_replica_id(request_id, affinity_request_id=affinity_request_id, session_id=session_id)

        bound_addr = self._affinity.get(request_id)
        if bound_addr is not None:
            replica_id = self._serviceable_replica_id_for_addr(bound_addr)
            if replica_id is not None:
                return replica_id
            self._affinity.pop(request_id, None)

        if affinity_request_id is not None:
            parent_addr = self._affinity.get(affinity_request_id)
            if parent_addr is not None:
                replica_id = self._serviceable_replica_id_for_addr(parent_addr)
                if replica_id is not None:
                    self._affinity[request_id] = parent_addr
                    return replica_id

        selection_task = task if task is not None else Task(request_id=request_id)
        candidates = self._collect_serviceable_replicas()
        if not candidates:
            return None

        preferred = self._select_talker_replica([rid for _, rid in candidates])
        lb_idx = (
            self._lb.select(selection_task, [rep for rep, _ in candidates])
            if preferred is None
            else next(i for i, (_, rid) in enumerate(candidates) if rid == preferred)
        )
        replica_info, replica_id = candidates[lb_idx]
        self._affinity[request_id] = replica_info.input_addr
        if replica_id in self._draining_replicas:
            self._affinity.pop(request_id, None)
            return self.preselect_replica_id(
                request_id, task, affinity_request_id=affinity_request_id, session_id=session_id
            )
        if session_id is not None:
            self._bind_session(session_id, replica_id)
            return self._sync_session_route(request_id, replica_id)
        return replica_id

    def _collect_serviceable_replicas(self, *, include_draining: bool = False) -> list[tuple[ReplicaInfo, int]]:
        """Return ``(ReplicaInfo, replica_id)`` for UP, attached replicas that take new work."""
        if self._hub is None:
            return []
        snap = self._hub.get_replicas_for_stage(self.stage_id)
        out: list[tuple[ReplicaInfo, int]] = []
        for rep in snap.replicas:
            if rep.status != ReplicaStatus.UP:
                continue
            replica_id = self._addr_to_replica_id.get(rep.input_addr)
            if replica_id is None:
                continue  # Hub knows about it but head-side client not attached yet.
            if self.clients[replica_id] is None:
                continue
            if replica_id in self._draining_replicas and not include_draining:
                continue
            out.append((rep, replica_id))
        return out

    def _serviceable_replica_id_for_addr(self, input_addr: str) -> int | None:
        """Return ``replica_id`` for ``input_addr`` iff currently UP + attached."""
        if self._hub is None:
            return None
        replica_id = self._addr_to_replica_id.get(input_addr)
        if replica_id is None or self.clients[replica_id] is None:
            return None
        snap = self._hub.get_replicas_for_stage(self.stage_id)
        for rep in snap.replicas:
            if rep.input_addr == input_addr and rep.status == ReplicaStatus.UP:
                return replica_id
        return None

    def bind(self, request_id: str, input_addr: str) -> None:
        """Explicitly record affinity (distributed mode)."""
        self._affinity[request_id] = input_addr

    def release(self, request_id: str) -> None:
        """Drop affinity (distributed mode) and legacy binding for ``request_id``."""
        self._affinity.pop(request_id, None)
        self.release_binding(request_id)

    def invalidate_addr(self, input_addr: str) -> list[str]:
        """Return requests routed to ``input_addr``, dropping their affinity rows."""
        affected: list[str] = [rid for rid, addr in self._affinity.items() if addr == input_addr]
        for rid in affected:
            self._affinity.pop(rid, None)
        return affected

    # ---- Legacy (non-distributed) route binding ----

    def bind_request_to_replica(self, request_id: str, replica_id: int) -> int:
        """Bind a real request to a required replica, without selecting a fallback.

        Call before input preprocessing or sender metadata construction, then
        pass the same pin to submission to recheck availability. Session
        reservations belong to the duplex placement owner, not this ledger.

        Pins use the explicit-routing ledger and availability checks. Translate
        routing errors for internal callers, which require a stage failure.
        """
        try:
            return self.bind_requested_replica(request_id, replica_id)
        except OmniClientError as exc:
            raise StageUnavailableError(
                f"stage {self.stage_id} pinned replica {replica_id} is unavailable or conflicting: {exc}"
            ) from exc

    def parallel_sample_parent_id(self, request_id: str) -> str | None:
        """The id of the n > 1 request whose sample (child request) is ``request_id``, else None."""
        request_states = getattr(self._output_processor, "request_states", None) or {}
        parent = getattr(request_states.get(request_id), "parent_req", None)
        return None if parent is None else parent.external_req_id

    def _local_replica_unavailability_reason(self, replica_id: int) -> str | None:
        """Return why a local replica slot cannot accept work, if any.

        Keep local automatic and explicit routing aligned by making both
        :meth:`is_replica_available` and :meth:`_validate_requested_replica`
        consume this shared check.
        """
        if not 0 <= replica_id < self.num_replicas:
            return f"out of range for {self.num_replicas} replica slot(s)"
        if self.clients[replica_id] is None:
            return "no local client is attached"
        if replica_id in self._unavailable_replicas:
            return "marked locally unavailable"
        return None

    def _validate_requested_replica(self, replica_id: int) -> str | None:
        """Validate a caller-selected replica without creating an affinity.

        Returns its input address in distributed mode and ``None`` otherwise.
        """
        input_addr: str | None = None
        reason = self._local_replica_unavailability_reason(replica_id)
        if reason is None and self.is_distributed:
            input_addr = self._replica_id_to_addr.get(replica_id)
            if input_addr is None:
                reason = "no distributed input address is recorded"
            elif self._serviceable_replica_id_for_addr(input_addr) != replica_id:
                reason = f"distributed address {input_addr} is not UP and serviceable"
        if reason is not None:
            logger.debug(
                "Rejecting requested stage-%s replica-%s: %s",
                self.stage_id,
                replica_id,
                reason,
            )
            raise OmniClientError(f"stage {self.stage_id} replica_id {replica_id} does not exist or is not available")
        return input_addr

    def validate_requested_replica(self, replica_id: int) -> None:
        """Read-only preflight for a caller-selected replica.

        Admission must validate again because membership can change after this
        method returns. This helper exists for frontend multimodal preprocessing,
        where rejecting an already-invalid route before processing avoids
        populating sender-cache entries that no replica will consume. Diffusion
        stages have no such cache, so admission alone checks them for draining,
        where the session that the request continues is known. The
        frontend intentionally calls it only for prompts with multimodal data;
        text-only explicit routes remain validated solely at admission.
        """
        self._validate_requested_replica(replica_id)
        if self.stage_type != "diffusion":
            self._reject_new_work_if_draining(replica_id)

    def _record_requested_replica(self, request_id: str, replica_id: int) -> int:
        """Record already-validated explicit routing intent."""

        reserved_replica_id = self._requested_replica_ids.get(request_id)
        if reserved_replica_id is not None and reserved_replica_id != replica_id:
            raise OmniClientError(
                f"request {request_id} already requested stage-{self.stage_id} "
                f"replica-{reserved_replica_id}, not replica-{replica_id}"
            )

        bound_replica_id = self.get_bound_replica_id(request_id)
        if bound_replica_id is not None:
            if bound_replica_id != replica_id:
                raise OmniClientError(
                    f"request {request_id} is already bound to stage-{self.stage_id} "
                    f"replica-{bound_replica_id}, not requested replica-{replica_id}"
                )
        self._requested_replica_ids[request_id] = replica_id
        return replica_id

    def reserve_requested_replica(self, request_id: str, replica_id: int, *, params: object = None) -> int:
        """Validate and record explicit intent without marking the request active.

        A draining replica only accepts a request it already owns, or one whose
        ``params`` continue a session it holds.
        """
        self._validate_requested_replica(replica_id)
        if replica_id in self._draining_replicas and not self._owns_work(replica_id, request_id, params):
            self._reject_new_work_if_draining(replica_id)
        return self._record_requested_replica(request_id, replica_id)

    def bind_requested_replica(self, request_id: str, replica_id: int) -> int:
        """Revalidate and activate a caller-requested stage-local replica.

        The caller has already assigned this work, so a drain that started in
        between does not reject it.
        """
        input_addr = self._validate_requested_replica(replica_id)
        self._record_requested_replica(request_id, replica_id)

        bound_replica_id = self.get_bound_replica_id(request_id)
        if bound_replica_id is not None:
            return bound_replica_id

        if self.is_distributed:
            assert input_addr is not None
            self._affinity[request_id] = input_addr
        else:
            self._request_bindings[request_id] = replica_id
        return replica_id

    def get_bound_replica_id(self, request_id: str) -> int | None:
        """Return the currently bound replica id for *request_id* if present.

        In distributed mode the binding may have been recorded via
        :meth:`pick`; we honor it transparently here.
        """
        legacy = self._request_bindings.get(request_id)
        if legacy is not None:
            return legacy
        addr = self._affinity.get(request_id)
        if addr is None:
            return None
        return self._addr_to_replica_id.get(addr)

    def get_bound_client(self, request_id: str) -> StagePoolClient | None:
        """Return the currently bound client for *request_id* if present."""
        replica_id = self.get_bound_replica_id(request_id)
        if replica_id is None:
            return None
        return self.clients[replica_id]

    def get_bound_llm_client(self, request_id: str) -> StagePoolLLMClient | None:
        """Return the currently bound LLM client for *request_id* if present."""
        client = self.get_bound_client(request_id)
        if client is None:
            return None
        return cast(StagePoolLLMClient, client)

    def replica_monitor_sample(self, replica_id: int) -> tuple[int, int]:
        """Return (outputs_queue_size, inflight) for orchestrator load diagnostics."""
        if replica_id < 0 or replica_id >= len(self.clients):
            return (0, 0)
        client = self.clients[replica_id]
        if client is None:
            return (0, 0)

        outputs_qsize = 0
        outputs_queue = getattr(client, "outputs_queue", None)
        if outputs_queue is not None:
            try:
                outputs_qsize = max(int(outputs_queue.qsize()), 0)
            except (AttributeError, NotImplementedError, RuntimeError, ValueError):
                pass

        if self._hub is not None:
            input_addr = self._client_input_addr(client)
            if input_addr is not None:
                for replica in self._hub.get_replicas_for_stage(self.stage_id).replicas:
                    if replica.input_addr == input_addr:
                        return (outputs_qsize, max(int(replica.queue_length), 0))
            # Distributed dispatch (pick): request_id -> input_addr in _affinity.
            inflight = sum(
                1 for input_addr in self._affinity.values() if self._addr_to_replica_id.get(input_addr) == replica_id
            )
        else:
            # Legacy local dispatch (select_replica_id): request_id -> replica_id.
            inflight = sum(1 for bound_replica_id in self._request_bindings.values() if bound_replica_id == replica_id)
        return (outputs_qsize, inflight)

    def bind_worker_request_id(self, request_id: str, worker_id: str) -> None:
        if request_id in self._worker_request_ids:
            raise RuntimeError(f"Stage {self.stage_id} already has a worker request for {request_id}")
        self._worker_request_ids[request_id] = worker_id

    def retire_worker_request_id(self, request_id: str) -> None:
        worker_id = self._worker_request_ids.pop(request_id, None)
        if worker_id is not None:
            self.schedule_release_request_resources([worker_id])

    def _worker_request(self, request: Any) -> Any:
        worker_id = self._worker_request_ids.get(request.request_id)
        if worker_id is None:
            return request
        # OutputProcessor owns the logical request. Only the wire copy is
        # renamed; chunk send and receive both use external_req_id.
        wire = copy(request)
        wire.request_id = wire.external_req_id = worker_id
        return wire

    def release_binding(self, request_id: str) -> None:
        """Drop the route binding for *request_id* in this stage."""
        self.retire_worker_request_id(request_id)
        self._request_bindings.pop(request_id, None)
        self._affinity.pop(request_id, None)
        self._requested_replica_ids.pop(request_id, None)
        self._request_watermarking.pop(request_id, None)
        self._watermark_results.pop(request_id, None)
        self._output_timestamps_by_request.pop(str(request_id), None)
        self._non_empty_first_output_timestamps_by_request.pop(str(request_id), None)
        self._audio_frames_by_request.pop(str(request_id), None)
        self._audio_sample_rate_by_request.pop(str(request_id), None)
        self._stage_payloads.pop(str(request_id), None)

    def get_payload_sender_info(self, request_id: str) -> PayloadSenderInfo | None:
        """Tell the next stage where to get this request's payload."""
        # For run requests, the payload is stored directly as bytes under the request ID
        if request_id in self._stage_payloads:
            return self._stage_payloads[request_id]
        if self.stage_type != "llm":
            return None
        sender_client = self.get_bound_client(request_id)
        if sender_client is None:
            sender_client = self.stage_client
        if sender_client is None:
            return None
        return cast(StagePoolLLMClient, sender_client).get_payload_sender_info()

    def release_bindings(self, request_ids: list[str]) -> None:
        """Drop route bindings for the given request ids in this stage."""
        for request_id in request_ids:
            self.release_binding(request_id)

    def release_replica_bindings(self, replica_id: int) -> list[str]:
        """Drop all route/session bindings owned by one physical replica."""
        released_request_ids = [
            request_id
            for request_id, bound_replica_id in list(self._request_bindings.items())
            if bound_replica_id == replica_id
        ]
        released_request_ids.extend(
            request_id
            for request_id, input_addr in list(self._affinity.items())
            if self._addr_to_replica_id.get(input_addr) == replica_id
        )
        released_request_ids = list(dict.fromkeys(released_request_ids))
        for request_id in released_request_ids:
            self.release_binding(request_id)
        self._retire_replica_sessions(replica_id)
        self._discard_aborted_processor_state(released_request_ids)
        return released_request_ids

    def _retire_replica_sessions(self, replica_id: int) -> None:
        for session_id, bound_replica_id in list(self._session_bindings.items()):
            if bound_replica_id == replica_id:
                self._session_bindings.pop(session_id, None)
                _remember_stale_session(self._stale_sessions, self._retired_sessions, session_id, bound_replica_id)

    def mark_replica_unavailable(self, replica_id: int) -> list[str]:
        """Evict a failed replica from admission and release its bindings."""
        if 0 <= replica_id < self.num_replicas:
            self._unavailable_replicas.add(replica_id)
            self._notify_membership_changed()
        return self.release_replica_bindings(replica_id)

    def is_replica_available(self, replica_id: int) -> bool:
        return self._local_replica_unavailability_reason(replica_id) is None

    def available_replica_ids(self) -> list[int]:
        return [replica_id for replica_id in range(self.num_replicas) if self.is_replica_available(replica_id)]

    def _accepting_replica_ids(self) -> list[int]:
        """Replicas that new work may be assigned to."""
        if self.is_distributed:
            return [replica_id for _, replica_id in self._collect_serviceable_replicas()]
        return [r for r in self.available_replica_ids() if r not in self._draining_replicas]

    def _owns_work(self, replica_id: int, request_id: str, params: object) -> bool:
        if replica_id in (self._requested_replica_ids.get(request_id), self.get_bound_replica_id(request_id)):
            return True
        try:
            session_id = session_id_of(params)
        except ValueError:
            return False
        return session_id is not None and self._session_bindings.get(session_id) == replica_id

    def _reject_new_work_if_draining(self, replica_id: int) -> None:
        if replica_id in self._draining_replicas:
            raise OmniClientError(
                f"stage {self.stage_id} replica_id {replica_id} is draining and takes no new requests",
                status_code=HTTPStatus.CONFLICT.value,
            )

    def set_replica_draining(self, replica_id: int, draining: bool) -> None:
        """Stop or resume assigning new work to one live replica.

        Repeating a call is a no-op. The last replica that takes new work cannot
        be drained, since every new request to the stage would then fail. A
        replica that reattaches to the slot starts undrained.
        """
        reason = self._local_replica_unavailability_reason(replica_id)
        if reason is not None:
            raise OmniClientError(
                f"stage {self.stage_id} replica_id {replica_id}: {reason}",
                status_code=HTTPStatus.NOT_FOUND.value,
            )
        if not draining:
            self._draining_replicas.discard(replica_id)
            return
        if replica_id in self._draining_replicas:
            return
        if not any(other != replica_id for other in self._accepting_replica_ids()):
            raise OmniClientError(
                f"stage {self.stage_id} replica_id {replica_id} is the last replica taking new requests",
                status_code=HTTPStatus.CONFLICT.value,
            )
        self._draining_replicas.add(replica_id)

    def replica_drain_statuses(self) -> list[ReplicaDrainStatus]:
        """Report the work still routed to each attached replica.

        A request counts until the whole pipeline is done with it, because a
        later stage may still read what this replica produced.
        """
        requests = self._replica_load()
        sessions = Counter(self._session_bindings.copy().values())
        return [
            ReplicaDrainStatus(
                stage_id=self.stage_id,
                replica_id=replica_id,
                draining=replica_id in self._draining_replicas,
                in_flight_requests=requests[replica_id],
                bound_sessions=sessions[replica_id],
            )
            for replica_id in self.available_replica_ids()
        ]

    # ---- Session affinity ----

    def _bind_session(self, session_id: str, replica_id: int) -> None:
        """Record a session -> replica binding, evicting the oldest when full.

        The caller has already decided the move is allowed (a pin, a cold
        restart, or the session's first request), so this only records the
        answer; a contradicting move is not repaired here.
        """
        previous = self._session_bindings.get(session_id)
        if previous is not None and previous != replica_id:
            # An explicit move (a caller pinning the request elsewhere, or a cold
            # restart after eviction): the old holder no longer serves this session.
            logger.warning(
                "stage %s session %s moves to replica %d despite a previous binding",
                self.stage_id,
                session_id,
                replica_id,
            )
        self._session_bindings.pop(session_id, None)
        self._session_bindings[session_id] = replica_id
        while len(self._session_bindings) > MAX_SESSION_BINDINGS:
            evicted = next(iter(self._session_bindings))
            self._session_bindings.pop(evicted, None)
            # This id was live, so it holds no loss record to retire. Keep the
            # defensive clears: a rebind while the id is still in either ledger
            # must not carry a stale verdict into the new binding.
            self._stale_sessions.pop(evicted, None)
            self._retired_sessions.pop(evicted, None)

    def session_replica_id(self, session_id: str, *, allow_cold: bool = True) -> int | None:
        """Replica that holds *session_id*, if it is still serviceable.

        A holder that is gone cannot serve the session, so the loss is recorded
        and this returns ``None`` for the caller to select a replica again --
        which means the continuation starts cold. Pass ``allow_cold=False`` to
        refuse it instead of silently losing the session's history.
        """
        replica_id = self._session_bindings.get(session_id)
        if replica_id is None:
            if not allow_cold and (session_id in self._stale_sessions or session_id in self._retired_sessions):
                raise StageUnavailableError(
                    f"stage {self.stage_id} session {session_id!r} lost its replica; "
                    "the continuation cannot be served from its history"
                )
            return None
        input_addr = self._input_addr_for_replica(replica_id)
        if self.is_replica_available(replica_id) and (
            not self.is_distributed
            or (input_addr is not None and self._serviceable_replica_id_for_addr(input_addr) == replica_id)
        ):
            return replica_id
        if not allow_cold:
            raise StageUnavailableError(
                f"stage {self.stage_id} session {session_id!r} is bound to replica {replica_id}, "
                "which is not live; the continuation cannot be served from its history"
            )
        # Cold restart: the binding is void and the history it held is unreachable.
        self._session_bindings.pop(session_id, None)
        _remember_stale_session(self._stale_sessions, self._retired_sessions, session_id, replica_id)
        return None

    def _session_holder(self, session_id: str) -> int | None:
        """Routing lookup: the holder, refreshed so an active session is evicted last."""
        replica_id = self.session_replica_id(session_id)
        if replica_id is not None:
            self._bind_session(session_id, replica_id)
        return replica_id

    def _sync_session_route(self, request_id: str, replica_id: int) -> int:
        """Record the route to a session holder for *request_id*.

        Abort routing and mid-request interactions look a request up through
        ``get_bound_replica_id`` (then ``_affinity`` for a later pick), so a session
        hit that recorded neither would leave abort with no binding and let an
        interaction or retry load-balance onto another replica.
        """
        self._request_bindings[request_id] = replica_id
        input_addr = self._input_addr_for_replica(replica_id)
        if input_addr is not None:
            self._affinity[request_id] = input_addr
        else:
            self._affinity.pop(request_id, None)
        return replica_id

    def _input_addr_for_replica(self, replica_id: int) -> str | None:
        """Registered input address of ``replica_id`` once a head-side client is attached."""
        return self._replica_id_to_addr.get(replica_id)

    def bind_session_replica(self, session_id: str, replica_id: int) -> int:
        """Record the replica that now holds *session_id*."""
        if not self.is_replica_available(replica_id):
            raise StageUnavailableError(
                f"stage {self.stage_id} replica {replica_id} cannot hold session {session_id!r}"
            )
        self._bind_session(session_id, replica_id)
        return replica_id

    def release_session(self, session_id: str) -> int | None:
        """Forget a session binding (the session closed, reset, or moved)."""
        self._stale_sessions.pop(session_id, None)
        self._retired_sessions.pop(session_id, None)
        return self._session_bindings.pop(session_id, None)

    def is_session_stale(self, session_id: str) -> bool:
        """Whether *session_id* lost a replica, so a continuation restarts cold."""
        return session_id in self._stale_sessions or session_id in self._retired_sessions

    def session_binding_count(self) -> int:
        return len(self._session_bindings)

    def _select_talker_replica(self, live: list[int]) -> int | None:
        if not self._balance_talker_replicas or set(live) != {0, 1}:
            return None
        replica_id = self._talker_route_cursor
        self._talker_route_cursor = 1 - replica_id
        return replica_id

    def select_code2wav_replica(self, request_id: str) -> int | None:
        """Select a Code2Wav replica before prewarming an unpinned HTTP turn."""
        if not self._route_code2wav_by_load or set(self._accepting_replica_ids()) != {0, 1}:
            return None
        existing = self.get_bound_replica_id(request_id)
        if existing is not None:
            return existing
        if request_id in self._requested_replica_ids:
            return None
        self._code2wav_route_cursor = (self._code2wav_route_cursor + 1) % 4
        return int(self._prefer_secondary_code2wav())

    def _replica_load(self) -> Counter:
        # The same turn can appear in several routing ledgers.
        return Counter(
            {
                **self._requested_replica_ids.copy(),
                **{req: self._addr_to_replica_id.get(addr) for req, addr in self._affinity.copy().items()},
                **self._request_bindings.copy(),
            }.values()
        )

    def _reference_digest(self, ref: torch.Tensor) -> bytes | None:
        """Return the placement digest for *ref*, or None when it is too large."""
        if ref.device.type != "cpu":
            return None
        if ref.numel() * ref.element_size() > self._MAX_REFERENCE_HASH_BYTES:
            return None
        return blake3(ref.detach().contiguous().view(torch.uint8).numpy()).digest(length=16)

    def select_reference_replica(self, request_id: str, ref: torch.Tensor) -> int | None:
        """Prefer the last worker for this reference when its queue is comparable."""
        if self.is_distributed:
            return None
        if request_id in self._requested_replica_ids or self.get_bound_replica_id(request_id) is not None:
            return None
        live = self._accepting_replica_ids()
        if len(live) < 2:
            return None
        # This digest only guides placement. The worker validates its own cache key.
        key = self._reference_digest(ref)
        load = self._replica_load()
        minimum = min(load[r] for r in live)
        previous = self._reference_replicas.pop(key, None) if key is not None else None
        # Serial requests can repeat one reference and leave other workers'
        # encoder graphs cold. Give each idle worker one initial request.
        unused = [r for r in live if r not in self._used_reference_replicas] if not any(load[r] for r in live) else []
        if not unused and previous in live and load[previous] <= minimum + 2:
            chosen = previous
        else:
            candidates = unused or [r for r in live if load[r] == minimum]
            chosen = next((r for r in candidates if r >= self._next_reference_replica), candidates[0])
            self._next_reference_replica = chosen + 1
        self._used_reference_replicas.add(chosen)
        if key is not None:
            self._reference_replicas[key] = chosen
            if len(self._reference_replicas) > 64:
                self._reference_replicas.popitem(last=False)
        return chosen

    def _prefer_secondary_code2wav(self) -> bool:
        """Compare live and reserved turns against each replica's capacity."""
        load = self._replica_load()
        primary, secondary = load[0], load[1]
        # The secondary shares its device with Thinker and Talker. Include
        # prewarm reservations and keep headroom for their shared allocations.
        if secondary >= self._code2wav_secondary_limit:
            return False
        if primary + secondary >= 8:
            primary_wait = (primary + 1) / self._code2wav_primary_weight
            secondary_wait = secondary + 1
            if abs(primary_wait - secondary_wait) >= 1:
                return secondary_wait < primary_wait
        return self._code2wav_route_cursor == 0

    def select_replica_id(
        self,
        request_id: str,
        *,
        affinity_request_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Pick a replica id for *request_id* and cache the choice (legacy path)."""
        if session_id is not None:
            # A session's history lives on one replica; the follow-up must reach it.
            holder = self._session_holder(session_id)
            if holder is not None:
                return self._sync_session_route(request_id, holder)
        cached = self.get_bound_replica_id(request_id)
        if cached is not None and self.clients[cached] is not None and self.is_replica_available(cached):
            return cached
        if cached is not None:
            # Cached replica is dead/unavailable: drop the stale binding.
            self.release_binding(request_id)

        chosen: int | None = None
        if affinity_request_id is not None:
            parent = self.get_bound_replica_id(affinity_request_id)
            if parent is not None and self.clients[parent] is not None and self.is_replica_available(parent):
                chosen = parent

        if chosen is None:
            live = self._accepting_replica_ids()
            if not live:
                raise StageUnavailableError(f"stage {self.stage_id} has no live replicas")
            chosen = self._select_talker_replica(live)
            if chosen is None:
                if len(live) == 1:
                    chosen = live[0]
                else:
                    # Round-robin over live, available replicas only.
                    start = self._next_replica_id % len(live)
                    chosen = live[start]
                    self._next_replica_id = (self._next_replica_id + 1) % len(live)
            self._request_bindings[request_id] = chosen
            if chosen in self._draining_replicas:
                self._request_bindings.pop(request_id, None)
                return self.select_replica_id(
                    request_id, affinity_request_id=affinity_request_id, session_id=session_id
                )

        self._request_bindings[request_id] = chosen
        if session_id is not None:
            self._bind_session(session_id, chosen)
        return chosen

    def _llm_client(self, replica_id: int) -> StagePoolLLMClient:
        client = self.clients[replica_id]
        if client is None:
            raise StageUnavailableError(f"stage {self.stage_id} replica {replica_id} is not attached")
        return cast(StagePoolLLMClient, client)

    def _diffusion_client(self, replica_id: int) -> StagePoolDiffusionClient:
        client = self.clients[replica_id]
        if client is None:
            raise StageUnavailableError(f"stage {self.stage_id} replica {replica_id} is not attached")
        return cast(StagePoolDiffusionClient, client)

    # ---- Metrics ----

    def build_stage_metrics(
        self,
        request_outputs: list[Any],
        *,
        submit_ts: float,
        submit_perf: float | None = None,
        request_timestamp: float,
        replica_id: int,
        sampling_params: Any | None = None,
        entry_stage_id: int = 0,
    ) -> StageRequestMetrics:
        """Build stage metrics for outputs produced on one replica."""
        if submit_perf is not None:
            stage_gen_time_ms = (_time.perf_counter() - submit_perf) * 1000.0
        else:
            stage_gen_time_ms = (_time.time() - submit_ts) * 1000.0
        scheduler_wait_ms = extract_diffusion_scheduler_wait_ms(request_outputs[0]) if request_outputs else None
        if scheduler_wait_ms is not None:
            if scheduler_wait_ms > stage_gen_time_ms:
                logger.warning(
                    "Stage-%s diffusion scheduler wait %.3f ms exceeds stage generation %.3f ms",
                    self.stage_id,
                    scheduler_wait_ms,
                    stage_gen_time_ms,
                )
            stage_gen_time_ms -= scheduler_wait_ms
        request_id = str(getattr(request_outputs[0], "request_id", "")) if request_outputs else ""
        native_text_metrics = {}
        if request_id:
            pop_native_text_metrics = getattr(self.output_processor, "pop_native_text_metrics", None)
            if callable(pop_native_text_metrics):
                native_text_metrics = pop_native_text_metrics(request_id)
        native_generation_tokens = native_text_metrics.get("num_generation_tokens")
        finish_reason = next(
            (
                str(reason)
                for request_output in reversed(request_outputs)
                for completion in reversed(iter_request_output_items(request_output))
                if (reason := getattr(completion, "finish_reason", None)) is not None
            ),
            None,
        )
        num_tokens_out = (
            max(int(native_generation_tokens), 0)
            if isinstance(native_generation_tokens, int) and not isinstance(native_generation_tokens, bool)
            else count_tokens_from_outputs(request_outputs)
        )
        num_tokens_in = 0
        if self.stage_id == entry_stage_id:
            for ro in request_outputs:
                ptids = getattr(ro, "prompt_token_ids", None)
                if ptids is not None:
                    num_tokens_in += len(ptids)

        metrics = self._replica_metrics[replica_id]
        metrics.batch_seq += 1
        batch_id = metrics.batch_seq
        metrics.agg_total_tokens += num_tokens_out
        metrics.agg_total_gen_time_ms += stage_gen_time_ms

        # Preserve required fields and completion/usage without optional diagnostics.
        stage_metrics = StageRequestMetrics(
            num_tokens_in=num_tokens_in,
            num_tokens_out=num_tokens_out,
            finish_reason=finish_reason,
            replica_id=replica_id,
            batch_id=batch_id,
            # This event summarizes one completed request. Execution batching
            # happens inside the model runner and is not observable here.
            batch_size=1,
            stage_gen_time_ms=stage_gen_time_ms,
            scheduler_queue_wait_ms=scheduler_wait_ms,
            rx_transfer_bytes=0,
            rx_decode_time_ms=0.0,
            rx_in_flight_time_ms=0.0,
            stage_stats=StageStats(
                total_token=metrics.agg_total_tokens,
                total_gen_time_ms=metrics.agg_total_gen_time_ms,
            ),
        )

        # Lightweight path which skips optional telemetry
        if not self.collect_stage_metrics:
            return stage_metrics

        output_timestamps = self._output_timestamps_by_request.pop(request_id, []) if request_id else []
        non_empty_first_output_ts = (
            self._non_empty_first_output_timestamps_by_request.pop(request_id, None) if request_id else None
        )
        output_unit_type = self._infer_output_unit_type(request_outputs, token_count=num_tokens_out)
        output_unit_count = self._count_output_units(
            request_outputs,
            unit_type=output_unit_type,
            fallback_token_count=num_tokens_out,
        )
        current_audio_frames, current_audio_sample_rate, _ = self._collect_audio_metrics(request_outputs)
        accumulated_audio_frames = self._audio_frames_by_request.pop(request_id, 0) if request_id else 0
        accumulated_audio_sample_rate = self._audio_sample_rate_by_request.pop(request_id, 0) if request_id else 0
        audio_generated_frames = max(accumulated_audio_frames, current_audio_frames)
        audio_sample_rate = accumulated_audio_sample_rate or current_audio_sample_rate
        audio_duration_s = (
            float(audio_generated_frames) / float(audio_sample_rate)
            if audio_generated_frames > 0 and audio_sample_rate > 0
            else 0.0
        )
        image_pixels = self._count_image_pixels(request_outputs) if output_unit_type == "image" else 0
        num_inference_steps = coerce_positive_int_scalar(getattr(sampling_params, "num_inference_steps", None)) or 0
        has_output_timestamps = bool(output_timestamps)
        now = _time.time()
        first_ts = output_timestamps[0] if has_output_timestamps else now
        serving_time_to_first_output_ms = (
            max((non_empty_first_output_ts - request_timestamp) * 1000.0, 0.0)
            if non_empty_first_output_ts is not None
            else 0.0
        )
        image_time_to_first_output_ms = (
            max((non_empty_first_output_ts - submit_ts) * 1000.0, 0.0)
            if non_empty_first_output_ts is not None and output_unit_type == "image"
            else 0.0
        )
        remaining_ms = max((now - first_ts) * 1000.0, 0.0)
        if output_unit_count > 1 and self._is_streaming_output_unit_type(output_unit_type):
            time_per_output_unit_ms = remaining_ms / float(output_unit_count - 1)
        else:
            time_per_output_unit_ms = 0.0
        inter_output_latencies_ms = [
            max((cur_ts - prev_ts) * 1000.0, 0.0) for prev_ts, cur_ts in zip(output_timestamps, output_timestamps[1:])
        ]
        inter_output_latency_ms = (
            sum(inter_output_latencies_ms) / float(len(inter_output_latencies_ms)) if inter_output_latencies_ms else 0.0
        )
        stage_metrics.audio_generated_frames = audio_generated_frames
        stage_metrics.audio_sample_rate = audio_sample_rate
        stage_metrics.audio_duration_s = audio_duration_s
        stage_metrics.image_pixels = image_pixels
        stage_metrics.num_inference_steps = num_inference_steps
        stage_metrics.output_unit_type = output_unit_type
        stage_metrics.output_unit_count = output_unit_count
        stage_metrics.serving_time_to_first_output_ms = serving_time_to_first_output_ms
        stage_metrics.image_time_to_first_output_ms = image_time_to_first_output_ms
        stage_metrics.time_per_output_unit_ms = time_per_output_unit_ms
        stage_metrics.inter_output_latency_ms = inter_output_latency_ms
        stage_metrics.inter_output_latencies_ms = inter_output_latencies_ms
        stage_metrics.vllm_ttft_ms = float(native_text_metrics.get("vllm_ttft_ms") or 0.0)
        stage_metrics.vllm_tpot_ms = float(native_text_metrics.get("vllm_tpot_ms") or 0.0)
        stage_metrics.vllm_itl_ms = float(native_text_metrics.get("vllm_itl_ms") or 0.0)
        stage_metrics.vllm_itls_ms = list(native_text_metrics.get("vllm_itls_ms") or [])
        # An absent key means the phase was not observed; keep it None, not 0.
        stage_metrics.vllm_queued_ms = native_text_metrics.get(defs.VLLM_QUEUED_MS)
        stage_metrics.vllm_prefill_ms = native_text_metrics.get(defs.VLLM_PREFILL_MS)
        stage_metrics.vllm_decode_ms = native_text_metrics.get(defs.VLLM_DECODE_MS)
        stage_metrics.vllm_num_preemptions = native_text_metrics.get(defs.VLLM_NUM_PREEMPTIONS)
        return stage_metrics

    def _infer_output_unit_type(self, request_outputs: list[Any], *, token_count: int) -> str:
        final_output_type = getattr(self.stage_client, "final_output_type", None)

        # Prefer declared modality over payload heuristics: video diffusion often
        # stores frames in ``images`` (see serving_video / output_formatter).
        if final_output_type in {"video", "videos"}:
            return "video"
        if final_output_type in {"image", "images"}:
            return "image"
        if self._has_video_output(request_outputs):
            return "video"
        if self._has_image_output(request_outputs):
            return "image"
        if self._has_audio_output(request_outputs) or final_output_type == "audio":
            return "audio"
        if self._has_trajectory_latent_output(request_outputs) or self._has_latent_output(request_outputs):
            return "latent"
        if final_output_type in {"latent", "latents"}:
            return "latent"
        if final_output_type == "text":
            return "text"
        if token_count > 0:
            return "stream"
        return "other"

    @staticmethod
    def _is_streaming_output_unit_type(unit_type: str) -> bool:
        return unit_type in {"text", "stream"}

    def _count_output_units(
        self,
        request_outputs: list[Any],
        *,
        unit_type: str,
        fallback_token_count: int,
    ) -> int:
        if unit_type == "audio":
            total_frames, _, _ = self._collect_audio_metrics(request_outputs)
            if total_frames > 0:
                return total_frames
        if unit_type == "image":
            total_images = sum(self._count_images(ro) for ro in request_outputs)
            if total_images > 0:
                return total_images
        if unit_type == "video":
            total_videos = sum(self._count_videos(ro) for ro in request_outputs)
            if total_videos > 0:
                return total_videos
            # Video payloads are commonly carried on ``images`` for diffusion.
            total_images = sum(self._count_images(ro) for ro in request_outputs)
            if total_images > 0:
                return total_images
        if unit_type == "latent":
            total_latents = sum(
                self._count_value_units(getattr(ro, "trajectory_latents", None))
                + self._count_value_units(getattr(ro, "latents", None))
                for ro in request_outputs
            )
            if total_latents > 0:
                return total_latents
        return int(fallback_token_count)

    def _has_audio_output(self, request_outputs: list[Any]) -> bool:
        for ro in request_outputs:
            for mm_output in iter_mm_outputs(ro):
                if isinstance(mm_output, Mapping) and mm_output.get("audio") is not None:
                    return True
        return False

    def _collect_audio_metrics(
        self,
        request_outputs: list[Any],
        *,
        use_default_sample_rate: bool = False,
    ) -> tuple[int, int, float]:
        total_frames = 0
        sample_rate = 0
        for ro in request_outputs:
            for mm_output in iter_mm_outputs(ro):
                if sample_rate <= 0:
                    sample_rate = self._infer_audio_sample_rate(mm_output, use_default=use_default_sample_rate)
                total_frames += count_audio_frames(mm_output)
        duration_s = (float(total_frames) / float(sample_rate)) if total_frames > 0 and sample_rate > 0 else 0.0
        return int(total_frames), int(sample_rate), duration_s

    def _infer_audio_sample_rate(
        self,
        mm_output: Mapping[str, Any] | None = None,
        *,
        use_default: bool = True,
    ) -> int:
        sources: list[Any] = []
        if mm_output is not None:
            sources.append(mm_output)
        sources.extend([self.stage_client, self._stage_vllm_config])
        if use_default:
            return defs.resolve_audio_sample_rate(sources)
        return defs.resolve_audio_sample_rate_or_none(sources) or 0

    def _has_image_output(self, request_outputs: list[Any]) -> bool:
        for ro in request_outputs:
            if self._count_images(ro) > 0:
                return True
        return False

    def _has_video_output(self, request_outputs: list[Any]) -> bool:
        for ro in request_outputs:
            if self._count_videos(ro) > 0:
                return True
        return False

    def _has_trajectory_latent_output(self, request_outputs: list[Any]) -> bool:
        return any(self._is_non_empty_value(getattr(ro, "trajectory_latents", None)) for ro in request_outputs)

    def _has_latent_output(self, request_outputs: list[Any]) -> bool:
        return any(self._is_non_empty_value(getattr(ro, "latents", None)) for ro in request_outputs)

    def _count_images(self, request_output: Any) -> int:
        total_images = self._count_value_units(getattr(request_output, "images", None))
        for mm_output in iter_mm_outputs(request_output):
            if isinstance(mm_output, Mapping):
                total_images += self._count_value_units(mm_output.get("image"))
                total_images += self._count_value_units(mm_output.get("images"))
        return total_images

    def _count_image_pixels(self, request_outputs: list[Any]) -> int:
        total_pixels = 0
        for ro in request_outputs:
            total_pixels += count_image_pixels(getattr(ro, "images", None))
            for mm_output in iter_mm_outputs(ro):
                if isinstance(mm_output, Mapping):
                    total_pixels += count_image_pixels(mm_output.get("image"))
                    total_pixels += count_image_pixels(mm_output.get("images"))
        return total_pixels

    def _count_videos(self, request_output: Any) -> int:
        total_videos = self._count_video_units(getattr(request_output, "video", None))
        total_videos += self._count_video_units(getattr(request_output, "videos", None))
        for mm_output in iter_mm_outputs(request_output):
            if isinstance(mm_output, Mapping):
                total_videos += self._count_video_units(mm_output.get("video"))
                total_videos += self._count_video_units(mm_output.get("videos"))
        return total_videos

    def has_non_empty_output(self, request_output: Any) -> bool:
        return self._has_non_empty_output(request_output)

    def _has_non_empty_output(self, request_output: Any) -> bool:
        if isinstance(request_output, PoolingRequestOutput):
            return self._is_non_empty_value(request_output.outputs.data)
        final_output_type = getattr(request_output, "final_output_type", None)
        if final_output_type is None:
            final_output_type = getattr(self.stage_client, "final_output_type", None)
        if final_output_type == "text":
            return any(bool(getattr(output, "text", "")) for output in iter_request_output_items(request_output))

        if getattr(request_output, "images", None):
            return True
        if getattr(request_output, "video", None) or getattr(request_output, "videos", None):
            return True
        if getattr(request_output, "trajectory_latents", None) is not None:
            return True
        custom_output = getattr(request_output, "_custom_output", None)
        if isinstance(custom_output, dict) and custom_output:
            return True
        for mm_output in iter_mm_outputs(request_output):
            if isinstance(mm_output, Mapping) and any(self._is_non_empty_value(value) for value in mm_output.values()):
                return True
        for output in iter_request_output_items(request_output):
            if getattr(output, "text", None):
                return True
            if self._is_non_empty_value(getattr(output, "data", None)):
                return True
            token_ids = getattr(output, "token_ids", None)
            if self._is_non_empty_value(token_ids):
                return True
            cumulative_token_ids = getattr(output, "cumulative_token_ids", None)
            if self._is_non_empty_value(cumulative_token_ids):
                return True
        return False

    @staticmethod
    def _is_non_empty_value(value: Any) -> bool:
        if value is None:
            return False
        shape = getattr(value, "shape", None)
        if shape is not None:
            return all(int(dim) > 0 for dim in shape)
        try:
            return len(value) > 0
        except TypeError:
            return True

    @staticmethod
    def _count_value_units(value: Any) -> int:
        if value is None:
            return 0
        shape = getattr(value, "shape", None)
        if shape is not None:
            return int(shape[0]) if len(shape) > 0 and int(shape[0]) > 0 else 0
        try:
            return len(value)
        except TypeError:
            return 1

    @staticmethod
    def _count_video_units(value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, (list, tuple)):
            return len(value)
        shape = getattr(value, "shape", None)
        if shape is not None:
            return 1 if all(int(dim) > 0 for dim in shape) else 0
        try:
            return len(value)
        except TypeError:
            return 1

    def record_output_timestamps(self, request_outputs: list[Any], *, output_ts: float | None = None) -> None:
        """Record all output timestamps and the first non-empty output timestamp."""
        if not self.collect_stage_metrics:
            return
        output_ts = _time.time() if output_ts is None else output_ts
        for request_output in request_outputs:
            request_id = getattr(request_output, "request_id", None)
            if request_id is None:
                continue
            rid = str(request_id)
            self._output_timestamps_by_request.setdefault(rid, []).append(output_ts)
            if self._has_non_empty_output(request_output):
                self._non_empty_first_output_timestamps_by_request.setdefault(rid, output_ts)
            audio_frames, audio_sample_rate, _ = self._collect_audio_metrics(
                [request_output],
                use_default_sample_rate=False,
            )
            if audio_frames > 0:
                self._audio_frames_by_request[rid] = self._audio_frames_by_request.get(rid, 0) + audio_frames
            if self._audio_sample_rate_by_request.get(rid, 0) <= 0 and audio_sample_rate > 0:
                self._audio_sample_rate_by_request[rid] = audio_sample_rate

    def will_watermark(self, params: OmniSamplingParams | PoolingParams) -> bool:
        """Whether this stage watermarks the outputs of a request with these params."""
        return bool(self._watermarkers) and not isinstance(params, PoolingParams) and params.watermarking is not False

    def maybe_update_watermarking_state(self, request_id: str, params: OmniSamplingParams | PoolingParams) -> None:
        if self._watermarkers:
            self._request_watermarking[request_id] = self.will_watermark(params)

    # ---- Stage-local admission ----

    def _validate_requested_replica_pin(
        self,
        requested_replica_id: int | None,
        pinned_replica_id: int | None,
    ) -> None:
        """Reject contradictory external and internal route requirements."""
        if (
            requested_replica_id is not None
            and pinned_replica_id is not None
            and requested_replica_id != pinned_replica_id
        ):
            raise OmniClientError(
                f"stage {self.stage_id} requested_replica_id {requested_replica_id} "
                f"conflicts with pinned_replica_id {pinned_replica_id}"
            )

    async def submit_initial(
        self,
        request_id: str,
        req_state: OrchestratorRequestState,
        request: Any,
        *,
        prompt_text: Any = None,
        affinity_request_id: str | None = None,
        pinned_replica_id: int | None = None,
        requested_replica_id: int | None = None,
        submit_kwargs: DiffusionSubmitKwargs | None = None,
        params_override: Any = None,
        expected_replica_id: int | None = None,
    ) -> int:
        """Submit a stage-entry request into this pool."""
        self._validate_requested_replica_pin(requested_replica_id, pinned_replica_id)
        params = params_override if params_override is not None else req_state.sampling_params_list[self.stage_id]
        # Direct engine callers may provide plain vLLM SamplingParams.
        if self.stage_type == "diffusion":
            params = OmniDiffusionSamplingParams.from_params(params)
        submit_kwargs = DiffusionSubmitKwargs() if submit_kwargs is None else submit_kwargs.copy()
        if self.stage_type == "diffusion":
            if isinstance(request, list):
                raise ValueError(
                    "Diffusion list-prompt batch requests are no longer supported. "
                    "Submit multiple independent requests to use scheduler batching."
                )
            payload_sender_info = getattr(request, "payload_sender_info", None)
            if payload_sender_info is not None:
                submit_kwargs.setdefault("payload_sender_info", payload_sender_info)
            # A reset is executed on the current holder so its worker releases KV and grants.
            session_id = session_id_of(params)
            resetting = session_id is not None and session_reset_requested(params)
            holder = self.session_replica_id(session_id, allow_cold=resetting) if session_id is not None else None
            explicit_replica_id = requested_replica_id if requested_replica_id is not None else pinned_replica_id
            # A continuation states its own chunk base. If the request continues
            # from a non-zero chunk but this pool has no live holder for the
            # session, its history is unreachable -- refuse it unless the caller
            # asked for an explicit reset. This check does not depend on how many
            # loss records the pool still remembers, so ageing one out cannot
            # silently turn the continuation into a cold start.
            if session_id is not None and holder is None and not resetting and session_chunk_base_of(params) > 0:
                raise StageUnavailableError(
                    f"stage {self.stage_id} session {session_id!r} continues from chunk "
                    f"{session_chunk_base_of(params)} but this pool holds no replica for it; "
                    "the continuation cannot be served from its history"
                )
            if holder is not None and explicit_replica_id is not None and holder != explicit_replica_id:
                raise StageUnavailableError(
                    f"stage {self.stage_id} request {request_id!r} pinned replica {explicit_replica_id}, "
                    f"but session {session_id!r} is held by replica {holder}"
                )
            if requested_replica_id is not None:
                replica_id = self.bind_requested_replica(request_id, requested_replica_id)
            elif pinned_replica_id is not None:
                replica_id = self.bind_request_to_replica(request_id, pinned_replica_id)
            elif resetting and holder is not None:
                replica_id = self.select_replica_id(request_id, session_id=session_id)
            else:
                replica_id = await self._pick_or_select(
                    request_id,
                    affinity_request_id=affinity_request_id,
                    session_id=session_id,
                )

            if session_id is not None:
                # One ledger: whatever replica this request runs on becomes the
                # session's holder (an explicit pin included).
                self._bind_session(session_id, replica_id)
            if req_state.trace is not None:
                req_state.trace.start_stage(self.stage_id, replica_id, self.stage_type)
            client = self._diffusion_client(replica_id)
            self.maybe_update_watermarking_state(request_id, params)
            await client.add_request_async(request_id, request, params, **submit_kwargs)
            return replica_id

        if requested_replica_id is not None:
            replica_id = self.bind_requested_replica(request_id, requested_replica_id)
        elif pinned_replica_id is not None:
            replica_id = self.bind_request_to_replica(request_id, pinned_replica_id)
        else:
            replica_id = await self._pick_or_select(
                request_id,
                affinity_request_id=affinity_request_id,
            )
        # A request whose multimodal cache keys name a replica must not move: that
        # replica's sender-cache entries may omit media the new one never received.
        if expected_replica_id is not None and replica_id != expected_replica_id:
            self.release_binding(request_id)
            raise StageUnavailableError(
                f"stage {self.stage_id} replica {expected_replica_id} keyed by {request_id} became "
                "unavailable before submit"
            )
        if self.clients[replica_id] is None:
            raise StageUnavailableError(f"stage {self.stage_id} replica {replica_id} is not attached")
        if req_state.trace is not None:
            req_state.trace.start_stage(self.stage_id, replica_id, "llm")
        self.maybe_update_watermarking_state(request_id, params)
        # SamplingParams.n > 1 fans out into child requests, as in vLLM's AsyncLLM.
        # Children keep the parent's external id, so aborting request_id reaches all.
        engine_requests = [request]
        parent_request = None
        if (getattr(params, "n", 1) or 1) > 1:
            parent_request = ParentRequest(request)
            engine_requests = []
            for index in range(params.n):
                child_request_id, child_params = parent_request.get_child_info(index)
                child_request = copy(request)
                child_request.request_id = child_request_id
                child_request.sampling_params = child_params
                if self.per_sample_kv:
                    _set_sample_global_request_id(child_request, per_sample_kv_request_id(request_id, index))
                engine_requests.append(child_request)
        added: list[str] = []
        try:
            for index, engine_request in enumerate(engine_requests):
                self.output_processor.add_request(
                    request=engine_request,
                    prompt=prompt_text,
                    parent_req=parent_request,
                    request_index=index,
                    queue=None,
                )
                added.append(engine_request.request_id)
        except Exception:
            self.release_binding(request_id)
            rollback = getattr(self.output_processor, "remove_request", None)
            if callable(rollback):
                for added_request_id in added:
                    rollback(added_request_id)
            raise

        try:
            for engine_request in engine_requests:
                await self._llm_client(replica_id).add_request_async(self._worker_request(engine_request))
        except BaseException:
            # Sending can fail or be cancelled after the engine accepted the
            # request. Abort while its replica binding is still available.
            try:
                await self.abort_requests([request_id])
            except (Exception, asyncio.CancelledError) as abort_error:
                # Keep routing and processor state so owner cleanup can retry.
                # A second cancellation must not replace the submission error.
                logger.warning(
                    "[StagePool] Failed to abort rejected submission for req=%s stage-%s: %r",
                    request_id,
                    self.stage_id,
                    abort_error,
                )
            else:
                self.release_binding(request_id)
                rollback = getattr(self.output_processor, "remove_request", None)
                if callable(rollback):
                    for added_request_id in added:
                        try:
                            rollback(added_request_id)
                        except Exception as rollback_error:
                            logger.warning(
                                "[StagePool] Failed to rollback output processor state for req=%s stage-%s: %s",
                                added_request_id,
                                self.stage_id,
                                rollback_error,
                            )
            raise
        return replica_id

    async def submit_update(
        self,
        request_id: str,
        req_state: OrchestratorRequestState,
        request: Any,
        *,
        prompt_text: Any = None,
        pinned_replica_id: int | None = None,
        requested_replica_id: int | None = None,
        submit_kwargs: DiffusionSubmitKwargs | None = None,
    ) -> int:
        """Submit a streaming update to an already admitted request."""
        self._validate_requested_replica_pin(requested_replica_id, pinned_replica_id)
        submit_kwargs = submit_kwargs or DiffusionSubmitKwargs()
        params = req_state.sampling_params_list[self.stage_id]
        if self.stage_type == "diffusion":
            params = OmniDiffusionSamplingParams.from_params(params)
        if requested_replica_id is not None:
            replica_id = self.bind_requested_replica(request_id, requested_replica_id)
        elif pinned_replica_id is not None:
            replica_id = self.bind_request_to_replica(request_id, pinned_replica_id)
        else:
            bound_replica_id = self.get_bound_replica_id(request_id)
            if bound_replica_id is None or self.clients[bound_replica_id] is None:
                replica_id = await self._pick_or_select(request_id)
            else:
                replica_id = bound_replica_id

        client = self.clients[replica_id]
        if client is None:
            raise StageUnavailableError(f"stage {self.stage_id} replica {replica_id} is not attached")

        self.maybe_update_watermarking_state(request_id, params)
        if self.stage_type == "diffusion":
            if isinstance(request, list):
                raise ValueError(
                    "Diffusion list-prompt batch requests are no longer supported. "
                    "Submit multiple independent requests to use scheduler batching."
                )
            await self._diffusion_client(replica_id).add_request_async(request_id, request, params, **submit_kwargs)
        else:
            # Refresh the shared output-processor state before yielding to the
            # stage client so streaming segments are merged against the latest
            # prompt/token metadata.
            try:
                self.output_processor.add_request(
                    request=request,
                    prompt=prompt_text,
                    parent_req=None,
                    request_index=0,
                    queue=None,
                )
                await self._llm_client(replica_id).add_request_async(self._worker_request(request))
            except Exception:
                rollback = getattr(self.output_processor, "remove_request", None)
                if callable(rollback):
                    try:
                        rollback(request_id)
                    except Exception as rollback_error:
                        logger.warning(
                            "[StagePool] Failed to rollback output processor update for req=%s stage-%s: %s",
                            request_id,
                            self.stage_id,
                            rollback_error,
                        )
                raise
        return replica_id

    async def append_text(self, update: TextInputUpdate) -> None:
        """Route only to the replica already owning this active request."""
        replica_id = self.get_bound_replica_id(update.request_id)
        if self.stage_type == "diffusion":
            raise ValueError("Text input append requires an AR stage")
        if replica_id is None or self.clients[replica_id] is None:
            raise StageUnavailableError(f"No active replica binding for input append: {update.request_id}")
        await self._llm_client(replica_id).append_text_async(update)

    async def submit_interaction(
        self,
        request_id: str,
        interaction: OmniInteractionPrompt,
    ) -> int:
        """Submit a midway interaction to an active diffusion (typically video generation) request."""
        replica_id = self.get_bound_replica_id(request_id)
        if replica_id is None or self.clients[replica_id] is None:
            replica_id = await self._pick_or_select(request_id)

        client = self._diffusion_client(replica_id)
        result = await client.submit_interaction_async(request_id, interaction)
        # Interaction may raise error if underlying check against ODConfig fails.
        if isinstance(result, dict) and result.get("error"):
            reason = result.get("reason") or "Unknown interaction RPC error"
            raise ValueError(str(reason))
        return replica_id

    async def _pick_or_select(
        self,
        request_id: str,
        *,
        affinity_request_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Bridge to ``pick`` in distributed mode or ``select_replica_id`` legacy."""
        if self.is_distributed:
            return await self.pick(request_id, affinity_request_id=affinity_request_id, session_id=session_id)
        return self.select_replica_id(request_id, affinity_request_id=affinity_request_id, session_id=session_id)

    # ---- Stage-local polling ----

    async def read_llm_raw_output(self, client: StagePoolLLMClient) -> EngineCoreOutputs | None:
        """Await one raw EngineCore batch from *client*; ``None`` if it is empty.

        Untimed read shared by both orchestration loops; the legacy loop bounds
        it through ``poll_llm_raw_output``.
        """
        outputs = await client.get_output_async()
        # Keep scheduler-only / finished-only batches. Omni schedulers mirror
        # upstream by emitting SchedulerStats on throttled ticks even when no
        # request output is produced, and dropping those batches loses KV/queue
        # gauges for that interval.
        if not outputs.outputs and outputs.scheduler_stats is None and not outputs.finished_requests:
            return None
        self._rehydrate_pooling_output_payloads(outputs)
        return outputs

    @staticmethod
    def _rehydrate_pooling_output_payloads(outputs: EngineCoreOutputs) -> None:
        """Restore dict-shaped pooling_output from its bytes carrier (MR V2).

        vLLM decodes EngineCoreOutput.pooling_output as a torch.Tensor, so MR
        V2 runners ship the per-request dict handoff via ``pooling_output_payload``
        with ``pooling_output=None``. Decode it back here so downstream stage-input
        processors see the same ``pooling_output`` shape as the legacy runner.
        """
        for eco in outputs.outputs:
            payload = getattr(eco, "pooling_output_payload", None)
            if payload is None:
                continue
            if getattr(eco, "pooling_output", None) is None:
                # deserialize_* returns the nested OmniPayload form; the producer
                # serialized a flat (dotted-key) pooler dict, and downstream
                # consumers (e.g. talker2code2wav_full_payload) read flat keys like
                # "codes.audio". Re-flatten to restore the exact on-wire shape.
                eco.pooling_output = flatten_payload(deserialize_additional_information(payload))
            eco.pooling_output_payload = None

    def _active_request_ids(self, raw_outputs: OmniEngineCoreOutputs) -> set[str]:
        """Get the requests in this batch that the output processor still holds."""
        request_states = self.output_processor.request_states
        return {eco.request_id for eco in raw_outputs.outputs if eco.request_id in request_states}

    async def process_llm_raw_outputs(
        self,
        replica_id: int,
        raw_outputs: OmniEngineCoreOutputs,
        iteration_stats: IterationStats | None = None,
        late_output: Callable[[OmniEngineCoreOutput], bool] | None = None,
    ) -> list[Any]:
        """Run the shared LLM output processor on one raw poll result.

        late_output returns True on outputs whose watermark status counts toward no period of their
        request, e.g., a duplex session's output after its turn was cancelled.
        """
        raw_client = self.clients[replica_id]
        if raw_client is None:
            return []
        client = cast(StagePoolLLMClient, raw_client)
        for eco in raw_outputs.outputs:
            # A payload can arrive after its request was cleaned up (e.g. aborted); don't keep it then.
            if eco.stage_payload is not None and self.get_bound_replica_id(eco.request_id) is not None:
                self._stage_payloads[eco.request_id] = eco.stage_payload

        processor = self.output_processor
        watermark_failed_request_ids = await self._process_watermark_outputs(raw_outputs.outputs, late_output)
        # NOTE: Careful about ordering here, we need to be careful to take this after
        # processing watermarks since an abort could also land during it
        active_request_ids = self._active_request_ids(raw_outputs) if self._watermarkers else set()

        processed = processor.process_outputs(
            raw_outputs.outputs,
            raw_outputs.timestamp,
            iteration_stats,
            weight_version=raw_outputs.weight_version,
        )

        if self._watermarkers:
            # Finalize watermarking metrics, now that we've updated finished requests
            finished_request_ids = active_request_ids - processor.request_states.keys()
            if self._strict_watermarking:
                # If it's strict, we also need to count watermarked reqs as finished
                finished_request_ids |= watermark_failed_request_ids & active_request_ids
            self._record_watermark_metrics(finished_request_ids)
            self._discard_completed_llm_watermark_state(raw_outputs.outputs, processor.request_states)
        # Use the same wall-clock source as OrchestratorRequestState.stage_submit_ts.
        # EngineCoreOutputs.timestamp may use a different clock base, which would
        # make TTFO negative and get clamped to 0.
        self.record_output_timestamps(processed.request_outputs, output_ts=_time.time())

        if processed.reqs_to_abort:
            await client.abort_requests_async([self._worker_request_ids.get(r, r) for r in processed.reqs_to_abort])
            if self._watermarkers:
                async with self._watermark_lock:
                    self._discard_watermark_state(processed.reqs_to_abort)

        if self.clients[replica_id] is client and raw_outputs.scheduler_stats is not None:
            processor.update_scheduler_stats(raw_outputs.scheduler_stats)

        if watermark_failed_request_ids:
            # Replace outputs that could not be watermarked with terminal errors
            request_outputs = [
                output for output in processed.request_outputs if output.request_id not in watermark_failed_request_ids
            ]
            return request_outputs + [
                self._watermark_error_output(request_id) for request_id in watermark_failed_request_ids
            ]
        return processed.request_outputs

    async def poll_llm_raw_output(
        self,
        replica_id: int,
        *,
        timeout_s: float = 0.001,
    ) -> EngineCoreOutputs | None:
        """Poll raw EngineCore outputs from one LLM replica once."""
        if not self.is_replica_available(replica_id):
            return None
        raw_client = self.clients[replica_id]
        if raw_client is None:
            return None
        client = cast(StagePoolLLMClient, raw_client)
        try:
            return await asyncio.wait_for(
                self.read_llm_raw_output(client),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            return None
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "[StagePool] read_llm_raw_output failed for stage-%s replica-%s",
                self.stage_id,
                replica_id,
            )
            raise

    async def push_dit_load(self, snapshot: DitLoadSnapshot) -> bool:
        """Push DiT load snapshot to all live AR replicas via UTILITY ZMQ."""
        payload = dict(snapshot)
        all_ok = True
        for replica_id in self.live_replica_ids():
            client = self.clients[replica_id]
            if client is None:
                continue
            call_utility = getattr(client, "call_utility_async", None)
            if call_utility is None:
                continue
            try:
                await asyncio.wait_for(
                    call_utility("omni_update_dit_load", payload),
                    timeout=self._DIT_LOAD_PUSH_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                logger.debug(
                    "[StagePool] push_dit_load timed out (%ss) for stage=%s replica=%s",
                    self._DIT_LOAD_PUSH_TIMEOUT_S,
                    self.stage_id,
                    replica_id,
                )
                all_ok = False
            except Exception:
                logger.warning(
                    "[StagePool] push_dit_load failed for stage=%s replica=%s",
                    self.stage_id,
                    replica_id,
                    exc_info=True,
                )
                all_ok = False
        return all_ok

    async def poll_dit_load(self, replica_id: int) -> tuple[int, int, list[str], list[str]] | None:
        """Query one DiT replica's ``(waiting, running, waiting_ids, running_ids)``."""
        raw_client = self.clients[replica_id]
        if raw_client is None or not hasattr(raw_client, "get_dit_load_async"):
            return None
        try:
            return await raw_client.get_dit_load_async()
        except Exception:
            logger.debug(
                "[StagePool] poll_dit_load failed for stage=%s replica=%s",
                self.stage_id,
                replica_id,
                exc_info=True,
            )
            return None

    def check_dit_health(self, replica_id: int) -> bool:
        """Check if a DiT replica is alive and responsive."""
        raw_client = self.clients[replica_id]
        if raw_client is None:
            return False
        check_fn = getattr(raw_client, "check_health", None)
        if check_fn is None:
            return True
        try:
            check_fn()
            return True
        except Exception:
            return False

    def poll_diffusion_output(self, replica_id: int) -> Any | None:
        """Drain one ready diffusion output from the given replica if present."""
        if not self.is_replica_available(replica_id):
            return None
        raw_client = self.clients[replica_id]
        if raw_client is None:
            return None
        return cast(StagePoolDiffusionClient, raw_client).get_diffusion_output_nowait()

    def _discard_completed_llm_watermark_state(
        self,
        outputs: list[Any],
        request_states: Mapping[str, RequestState],
    ) -> None:
        """Discard watermark state for completed LLM requests."""
        request_ids = [
            output.request_id
            for output in outputs
            if isinstance(output, OmniEngineCoreOutput) and output.request_id not in request_states
        ]
        self._discard_watermark_state(request_ids)

    def end_watermark_period(
        self,
        request_ids: Sequence[str],
        *,
        count_all_statuses: bool,
    ) -> None:
        """Close a duplex reply's watermark period and update metrics.

        If `count_all_statuses` is True, we publish watermarked and no-media counts.
        Otherwise we only publish pending failures, which is needed since duplex sessions
        have long running requests for processor states.
        """
        if not self._watermarkers:
            return
        # Skip finished requests and strict watermark failures since these
        # would already have been counted by process_llm_raw_outputs
        running_request_ids = [
            request_id
            for request_id in request_ids
            if request_id in self.output_processor.request_states
            and not (self._strict_watermarking and self._watermark_results.get(request_id) is WatermarkStatus.SKIPPED)
        ]
        counted_ids = [
            request_id
            for request_id in running_request_ids
            if count_all_statuses or self._watermark_results.get(request_id) is WatermarkStatus.SKIPPED
        ]
        if counted_ids:
            self._record_watermark_metrics(counted_ids)
        for request_id in running_request_ids:
            self._watermark_results.pop(request_id, None)

    def _record_watermark_metrics(self, request_ids: Iterable[str]) -> None:
        """Updates counters for watermarking metrics."""
        count_watermark_status(
            request_ids,
            prom_metrics=self._prom_metrics,
            modalities=self._watermarkers.keys(),
            request_watermarking=self._request_watermarking,
            watermark_results=self._watermark_results,
        )

    def _should_watermark(self, request_id: str) -> bool:
        """Indicates whether a given request should watermark or not."""
        if request_id in self._request_watermarking:
            return self._request_watermarking[request_id]
        if self.get_bound_replica_id(request_id) is not None:
            raise RuntimeError(f"Missing watermarking state for active request {request_id}")
        return False

    def _handle_late_watermark_results(
        self,
        outputs: Sequence[OmniEngineCoreOutput | OmniRequestOutput],
        failed_request_ids: set[str],
        late_output: Callable[[OmniEngineCoreOutput], bool] | None,
    ) -> set[str]:
        """Count late duplex failures and return IDs to exclude from the current reply.

        In non-strict mode, a late failure contributes a separate skipped count.
        """
        if late_output is None or self._strict_watermarking:
            return set()

        late_request_ids = {
            output.request_id for output in outputs if isinstance(output, OmniEngineCoreOutput) and late_output(output)
        }
        if self._prom_metrics is not None:
            # Increment each modality's skip counter if this is a failure
            # TODO: This should handle per modality failure as well when we implement it
            # it in the payload watermarking. When that happens, it's probably cleanest to
            # move this in there.
            for _ in failed_request_ids & late_request_ids:
                for modality in self._watermarkers:
                    self._prom_metrics.count_request_watermark_status(modality, WatermarkStatus.SKIPPED.value)
        return late_request_ids

    async def _process_watermark_outputs(
        self,
        outputs: Sequence[OmniEngineCoreOutput | OmniRequestOutput],
        late_output: Callable[[OmniEngineCoreOutput], bool] | None = None,
    ) -> set[str]:
        """Watermark outputs off-loop while serializing state access.

        Returns the request ids that must fail because their outputs could not be
        watermarked in strict mode. If we aren't running in strict mode, return the
        empty set, since we'll just keep the unwatermarked outputs.
        """
        watermark_failed_request_ids: set[str] = set()
        if self._watermarkers and (
            outputs := [output for output in outputs if self._should_watermark(output.request_id)]
        ):
            async with self._watermark_lock:
                worker = asyncio.create_task(asyncio.to_thread(watermark_outputs, outputs, self._watermarkers))
                try:
                    results = await asyncio.shield(worker)
                    watermark_failed_request_ids = results.failed_request_ids
                    # Check duplex lateness after watermarking because the session can advance while the worker runs.
                    late_request_ids = self._handle_late_watermark_results(
                        outputs, watermark_failed_request_ids, late_output
                    )

                    # Update success / failure cases for requests meant to be watermarked
                    for request_id in results.watermarked_request_ids - late_request_ids:
                        if request_id in self._request_watermarking and request_id not in self._watermark_results:
                            self._watermark_results[request_id] = WatermarkStatus.WATERMARKED
                    for request_id in watermark_failed_request_ids - late_request_ids:
                        if request_id in self._request_watermarking:
                            self._watermark_results[request_id] = WatermarkStatus.SKIPPED
                except asyncio.CancelledError:
                    await worker
                    raise
        return watermark_failed_request_ids if self._strict_watermarking else set()

    @staticmethod
    def _watermark_error_output(request_id: str) -> OmniRequestOutput:
        """Build the terminal error output for a request that failed strict watermarking."""
        return OmniRequestOutput.from_error(request_id, "Failed to watermark output")

    async def process_diffusion_output(self, output: OmniRequestOutput) -> OmniRequestOutput:
        """Watermark one diffusion output without blocking the event loop."""
        if await self._process_watermark_outputs([output]):
            output = self._watermark_error_output(output.request_id)
        if self._watermarkers and output.finished:
            self._record_watermark_metrics([output.request_id])
        return output

    def _discard_watermark_state(self, request_ids: list[str]) -> None:
        """Discard retained watermark state for the given requests."""
        for watermarker in self._watermarkers.values():
            for request_id in request_ids:
                watermarker.discard_request_state(request_id)

    # ---- Stage-local control plane ----

    async def abort_requests(self, request_ids: list[str]) -> list[tuple[str, Any]]:
        """Abort the given requests in this stage pool.

        Request-bound abort routing stays inside the pool because route affinity
        (``request_id -> replica_id``) is pool-owned.

        For AR stages, collect terminal abort ``RequestOutput`` objects from
        output-processor state *before* EngineCore abort so partial tokens
        generated so far are preserved. Diffusion stages return no abort
        outputs (whole-sample retry remains the recovery path).
        """
        if not request_ids:
            return []

        request_ids_by_replica: dict[int, list[str]] = {}
        for request_id in request_ids:
            replica_id = self.get_bound_replica_id(request_id)
            if replica_id is None:
                logger.debug("[StagePool] abort: no live binding for req=%s in stage-%s", request_id, self.stage_id)
                continue
            request_ids_by_replica.setdefault(replica_id, []).append(request_id)

        abort_outputs: list[tuple[str, Any]] = []
        watermark_abort_ids: list[str] = []
        is_diffusion = self.stage_type == "diffusion"
        for replica_id, replica_request_ids in request_ids_by_replica.items():
            # Orchestrator ids are OP external ids; EngineCore may use a
            # different internal request_id assigned by InputProcessor.
            # Always key collected outputs by the orchestrator id we passed
            # (internal=False), never by RequestOutput.request_id — some stages
            # still surface EngineCore/internal ids and would drop the prefix.
            engine_abort_ids = list(replica_request_ids)
            if not is_diffusion and self._output_processor is not None:
                collect = getattr(self._output_processor, "abort_requests_collecting_outputs", None)
                if collect is not None:
                    engine_abort_ids = []
                    for orch_req_id in replica_request_ids:
                        collected_ids, stage_outputs = collect(
                            [orch_req_id],
                            internal=False,
                            commit_state=False,
                        )
                        for req_out in stage_outputs:
                            abort_outputs.append((orch_req_id, req_out))
                        if collected_ids:
                            engine_abort_ids.extend(collected_ids)
                        else:
                            engine_abort_ids.append(orch_req_id)
                else:
                    aborted = self._output_processor.abort_requests(replica_request_ids, internal=False)
                    if aborted:
                        engine_abort_ids = list(aborted)
            watermark_abort_ids.extend(engine_abort_ids)
            client = self.clients[replica_id]
            if client is not None:
                await client.abort_requests_async([self._worker_request_ids.get(r, r) for r in engine_abort_ids])
            # An evicted engine cannot produce further output. Release its
            # retained processor state without sending another abort RPC.
            self._discard_aborted_processor_state(replica_request_ids)

        if self._watermarkers:
            async with self._watermark_lock:
                self._discard_watermark_state(watermark_abort_ids)
        return abort_outputs

    def _discard_aborted_processor_state(self, request_ids: list[str]) -> None:
        if not request_ids or self.stage_type == "diffusion":
            return
        commit = getattr(self._output_processor, "commit_aborted_request_state", None)
        if callable(commit):
            commit(request_ids, internal=False)

    def schedule_release_request_resources(self, request_ids: list[str]) -> None:
        """Queue a best-effort release of *request_ids* on every live replica.

        Broadcast rather than binding-routed: the orchestrator releases route
        bindings as part of the same teardown, so a binding lookup here would
        race it. The engine-core handler is idempotent for unknown ids.

        Each replica batches independently: ids of requests that finish while
        its release RPC is in flight go out together in its next RPC, and a
        hung replica delays only its own batches (bounded by
        ``RELEASE_RPC_TIMEOUT_S`` per RPC).
        """
        if not request_ids or not self._has_native_mrv2_data_plane:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning(
                "[StagePool-%s] no running event loop; skipped reclaim of transfer resources for %s",
                self.stage_id,
                request_ids,
            )
            return
        for replica_id in self.live_replica_ids():
            pending = self._pending_releases.setdefault(replica_id, {})
            pending.update(dict.fromkeys(request_ids))
            if replica_id not in self._release_flushers:
                self._release_flushers[replica_id] = loop.create_task(self._flush_replica_releases(replica_id))

    async def _flush_replica_releases(self, replica_id: int) -> None:
        pending = self._pending_releases[replica_id]
        try:
            while pending:
                # Let completions handled in this loop pass join the batch.
                await asyncio.sleep(0)
                ids = list(pending)
                pending.clear()
                # Resolve the client per RPC: the replica may have been removed or replaced.
                client = self.clients[replica_id] if replica_id < len(self.clients) else None
                call = getattr(client, "call_utility_async", None)
                if call is None:
                    return
                try:
                    await asyncio.wait_for(
                        call("omni_release_request_resources", ids), timeout=self.RELEASE_RPC_TIMEOUT_S
                    )
                except Exception as e:
                    logger.warning(
                        "[StagePool-%s] release_request_resources on replica %s failed: %r",
                        self.stage_id,
                        replica_id,
                        e,
                    )
        finally:
            # No await from here on, so a concurrent schedule cannot slip in
            # between: the next one starts a fresh batch and sender.
            del self._pending_releases[replica_id]
            del self._release_flushers[replica_id]

    async def prepare_first_frame_weight_change(
        self, targets: set[int], has_active_requests: bool, timeout: float | None
    ) -> str | None:
        codec_id = self.first_frame_codec_stage_id
        if codec_id is None or targets.isdisjoint((self.stage_id, codec_id)):
            return None
        for replica_id in self.live_replica_ids():
            ready = await self.collective_rpc(
                replica_id, "prepare_first_frame_weight_change", timeout, args=(has_active_requests,)
            )
            # Each eligible replica has one worker. A timeout or an unsupported
            # RPC cannot confirm that new requests will use the downstream codec.
            if ready != [True]:
                return f"Stage {self.stage_id} replica {replica_id} could not disable first-frame delivery: {ready}"
        return None

    async def _llm_weight_rpc(
        self,
        client: StagePoolLLMClient,
        method: str,
        timeout: float | None,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> list[bool | None]:
        """Collect every worker vote before combining internal DP engine results."""
        engines = tuple(client.core_engines)
        world_size = self._stage_vllm_config.parallel_config.world_size
        if not engines or world_size < 1:
            raise WeightUpdateUnavailableError("No workers available for weight transfer")

        call = client.call_utility_all_async("collective_rpc", method, timeout, args, kwargs)
        results = await asyncio.wait_for(call, timeout=timeout)
        if tuple(client.core_engines) != engines or len(results) != len(engines):
            raise WeightUpdateUnavailableError(f"{method} did not confirm all {len(engines)} EngineCores")
        for engine, replies in zip(engines, results):
            if not isinstance(replies, list) or len(replies) != world_size:
                raise WeightUpdateUnavailableError(
                    f"{method} expected {world_size} worker replies from EngineCore {engine!r}"
                )
        return [reply for replies in results for reply in replies]

    async def collective_rpc(
        self,
        replica_id: int,
        method: str,
        timeout: float | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any] | Any:
        """Dispatch a stage-scoped control-plane RPC to one physical route.

        EngineCore control methods (``pause_scheduler``, ``resume_scheduler``,
        ``sleep``, ``wake_up``) propagate worker exceptions. Capability probes
        and other RPCs still return ``{"supported": False, "error": ...}``.
        Typed-argument helpers (``add_lora``) use their client helper and report
        a plain ``bool`` like the diffusion subprocess path. They never return an
        error dict: ``AsyncOmni._coerce_stage_bool`` reduces a non-empty dict to
        ``True``, so a failed load would otherwise be reported as success.
        """
        args = tuple(args or ())
        kwargs = dict(kwargs or {})
        client = self.clients[replica_id]
        if client is None:
            if method in self._TYPED_ARG_ASYNC_METHODS:
                logger.warning(
                    "[StagePool] stage=%s replica=%s is not attached; %s reported as failed",
                    self.stage_id,
                    replica_id,
                    method,
                )
                return False
            return {
                "supported": False,
                "error": f"stage {self.stage_id} replica {replica_id} is not attached",
            }
        try:
            if self.stage_type != "diffusion" and method in WEIGHT_TRANSFER_RPC_METHODS:
                return await self._llm_weight_rpc(cast(StagePoolLLMClient, client), method, timeout, args, kwargs)

            if self.stage_type != "diffusion" and method in self._ENGINE_CORE_CONTROL_ASYNC_METHODS:
                client_method = getattr(client, f"{method}_async", None)
                if callable(client_method):
                    result = client_method(*args, **kwargs)
                    if timeout is not None:
                        return await asyncio.wait_for(result, timeout=timeout)
                    return await result
                if method in self._CACHE_RESET_METHODS or method == "release_kv_cache_memory":
                    return {"supported": False, "error": f"EngineCore helper {method}_async is unavailable"}

            if self.stage_type != "diffusion" and method in self._TYPED_ARG_ASYNC_METHODS:
                # ``add_lora`` carries a LoRARequest dataclass; msgpack turns it
                # into a list on the generic path and the worker then raises
                # ``'list' object has no attribute 'lora_int_id'``.
                # These helpers report a plain bool like the diffusion path, so
                # every failure returns False: an error dict would be reduced to
                # True by ``AsyncOmni._coerce_stage_bool`` and report a load
                # that never happened.
                client_method = getattr(client, f"{method}_async", None)
                if not callable(client_method):
                    logger.warning(
                        "[StagePool] stage=%s replica=%s does not expose %s_async; %s reported as failed",
                        self.stage_id,
                        replica_id,
                        method,
                        method,
                    )
                    return False
                result = client_method(*args, **kwargs)
                if timeout is not None:
                    return await asyncio.wait_for(result, timeout=timeout)
                return await result

            result = await client.collective_rpc_async(
                method=method,
                timeout=timeout,
                args=args,
                kwargs=kwargs,
            )
            if method in WEIGHT_TRANSFER_RPC_METHODS and isinstance(result, dict) and result.get("error") is True:
                raise RuntimeError(result.get("reason", "Diffusion weight RPC failed"))
            return result
        except Exception as exc:
            logger.exception(
                "[StagePool] collective_rpc failed: stage=%s replica=%s method=%s",
                self.stage_id,
                replica_id,
                method,
            )
            if method in self._ENGINE_CORE_CONTROL_ASYNC_METHODS and method not in self._CACHE_RESET_METHODS:
                raise
            if method in self._TYPED_ARG_ASYNC_METHODS:
                # Same bool contract as above; the reason is in the log line
                # emitted just above this branch.
                return False
            if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
                error = f"{type(exc).__name__}: {method} timed out after {timeout}s"
            else:
                error = str(exc) or repr(exc)
            failure: dict[str, str | bool] = {"supported": False, "error": error}
            if method in WEIGHT_TRANSFER_RPC_METHODS:
                worker_error = isinstance(exc, (TypeError, ValueError, RuntimeError)) or error.startswith(
                    "Call to collective_rpc method failed:"
                )
                failure["unavailable"] = (
                    not worker_error
                    or isinstance(exc, (OSError, asyncio.TimeoutError, EngineDeadError, WeightUpdateUnavailableError))
                    or "timed out" in error.lower()
                    or "timeout" in error.lower()
                )
            return failure

    def shutdown_replica(self, replica_id: int) -> None:
        """Shutdown one backend handle in this stage pool."""
        if replica_id >= len(self.clients):
            return
        client = self.clients[replica_id]
        if client is None:
            return
        try:
            client.shutdown()
            logger.info(
                "[StagePool] Stage %d replica %d shut down",
                self.stage_id,
                replica_id,
            )
        except Exception as e:
            logger.warning(
                "[StagePool] Failed to shutdown stage %d replica %d: %s",
                self.stage_id,
                replica_id,
                e,
            )

    def evict_replica(self, replica_id: int) -> None:
        """Shut down a replica and remove it from the live set.

        After eviction ``live_replica_ids`` / ``live_num_replicas`` no longer
        include this slot, so the orchestrator stops polling and dispatching to
        it (per-replica fault isolation). The slot is left as a ``None`` hole,
        consistent with ``num_replicas``.
        """
        # replica_id should always come from live_replica_ids() (a valid, live
        # index). Fail loud on an out-of-range id rather than letting a negative
        # index wrap or IndexError on the next line; an ``assert`` would be
        # stripped under ``python -O``, silently leaving a dead replica in the
        # live set and breaking isolation.
        if not 0 <= replica_id < len(self.clients):
            raise ValueError(f"evict_replica: replica_id {replica_id} out of range (num_replicas={len(self.clients)})")
        self.shutdown_replica(replica_id)
        self._retire_replica_sessions(replica_id)
        self.clients[replica_id] = None
        self._notify_membership_changed()
