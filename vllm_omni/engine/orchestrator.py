# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Orchestrator for vLLM-Omni multi-stage runtime.

Runs inside a background thread with its own asyncio event loop.
Owns logical request progression across stage pools and handles
stage-to-stage transfer logic.

Distributed membership (replica attach/detach, hub monitoring) is
handled by :class:`MembershipController`, which is injected optionally.
"""

from __future__ import annotations

import asyncio
import copy
import os
import shutil
import threading
import time as _time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import janus
import numpy as np
import torch
from opentelemetry.trace import Tracer
from vllm.config import ModelConfig
from vllm.exceptions import VLLMClientError
from vllm.logger import init_logger
from vllm.multimodal.cache import LruKeyReplicatedSenderCache
from vllm.multimodal.cache.shm import ShmObjectStoreSenderCache
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest, FinishReason
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.metrics.stats import IterationStats

from vllm_omni._rust_control import native_control
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    uses_native_mrv2_data_plane,
    uses_native_qwen3_omni_resumable,
)
from vllm_omni.data_entry_keys import (
    ASYNC_CHUNK_PREWARM_NS,
    FIRST_AUDIO_KEY,
    FIRST_AUDIO_REQUIRED_KEY,
    RETURN_STAGE_PAYLOAD_KEY,
)
from vllm_omni.diffusion.data import is_diffusion_request_started_output
from vllm_omni.distributed.omni_connectors.utils.config import stage_receives_chunks
from vllm_omni.distributed.omni_connectors.utils.kv_utils import PER_SAMPLE_KV_COUNT_KEY
from vllm_omni.distributed.weight_sharing.runtime import SharingRuntime
from vllm_omni.engine import (
    AdditionalInformationEntry,
    AdditionalInformationPayload,
    OmniEngineCoreRequest,
    PayloadSenderInfo,
)
from vllm_omni.engine._python_graph_policy import PythonGraphPolicy
from vllm_omni.engine.async_engine_utils import apply_omni_final_stage_metadata, scope_stage_replica_mm_uuids
from vllm_omni.engine.cfg_companion_tracker import CfgCompanionTracker
from vllm_omni.engine.dit_load_state import DitLoadState
from vllm_omni.engine.errors import NativeKVHandoffError
from vllm_omni.engine.membership_controller import MembershipController
from vllm_omni.engine.messages import (
    AbortRequestMessage,
    AbortResultMessage,
    AddCompanionRequestMessage,
    CollectiveRPCRequestMessage,
    CollectiveRPCResultMessage,
    EngineQueueMessage,
    ErrorMessage,
    InteractionMessage,
    MMCacheInvalidationMessage,
    NextStageInputMessage,
    OutputMessage,
    OutputQueueWriter,
    RegisterRemoteReplicaMessage,
    ShutdownRequestMessage,
    StageMetricsMessage,
    StageSubmissionMessage,
    TextInputUpdate,
    UnregisterRemoteReplicaMessage,
)
from vllm_omni.engine.orchestrator_monitor import (
    _NULL_ORCH_MONITOR,
    OrchestratorMonitorBase,
    create_orch_monitor,
    replica_key,
)
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.engine.shared_request_queue import SharedRequestQueue
from vllm_omni.engine.stage_client import DiffusionSubmitKwargs
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_init_utils import StageMetadata
from vllm_omni.engine.stage_pool import DeadSubmitError, StagePool, StageRequestMetrics, StageUnavailableError
from vllm_omni.errors import DEFAULT_CLIENT_ERROR_TYPE, OmniClientError
from vllm_omni.inputs.data import OmniPromptType, OmniSamplingParams
from vllm_omni.metrics import definitions as metric_defs
from vllm_omni.metrics.prometheus import OmniRequestCounter
from vllm_omni.metrics.stat_logger import OmniPrometheusStatLogger
from vllm_omni.metrics.utils import DIFFUSION_METRICS_ONLY_REQUEST_ID
from vllm_omni.outputs import OmniRequestOutput, StagePostWarmupMemoryStats
from vllm_omni.tracing import RequestTrace

if TYPE_CHECKING:
    from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
    from vllm_omni.engine.stage_client import StagePoolClient

logger = init_logger(__name__)


def cleanup_request_artifact_dirs(artifact_dirs: set[str] | list[str]) -> None:
    for artifact_dir in artifact_dirs:
        shutil.rmtree(artifact_dir, ignore_errors=True)


# The orchestration loop is event-driven by default: one reader task per live
# LLM stage replica awaits its client directly — the same pattern vLLM's own
# AsyncLLM output handler uses — and feeds a single serial dispatch queue.
# VLLM_OMNI_EVENT_DRIVEN_ORCH=0 selects the legacy 1 ms poll loop instead.
_EVENT_DRIVEN_ORCH_ENV = "VLLM_OMNI_EVENT_DRIVEN_ORCH"

# How often the event-driven loop reconciles its reader-task set against
# `available_replica_ids()` (elastic membership, replica eviction) while idle.
_ORCH_READER_RECONCILE_INTERVAL_S = 0.5

# Prompt fields an async-chunk prewarm placeholder replaces or serializes itself.
_PREWARM_UNCOPIED_PROMPT_KEYS = frozenset(
    ("prompt_token_ids", "multi_modal_data", "mm_processor_kwargs", "additional_information")
)


def _event_driven_orch_enabled() -> bool:
    value = os.environ.get(_EVENT_DRIVEN_ORCH_ENV)
    if value is None:
        return True
    return value.strip().lower() in ("1", "true", "yes", "on")


def _stage_request_error_text(eco: Any, fallback: str) -> tuple[str, str | None]:
    """Prefer RequestError.message over stop_reason for a stage failure.

    A paused engine sets ``error`` and leaves ``stop_reason`` unset. Bare
    ``FinishReason.ERROR`` outputs keep the historical fallback.
    """
    request_error = getattr(eco, "error", None)
    message = getattr(request_error, "message", None)
    code = getattr(request_error, "code", None)
    if isinstance(message, str) and message:
        return message, code if isinstance(code, str) else None
    stop_reason = getattr(eco, "stop_reason", None)
    if isinstance(stop_reason, str) and stop_reason:
        return stop_reason, None
    return fallback, None


def _build_terminal_empty_output(
    request_id: str,
    *,
    final_output_type: str | None,
    audio_sample_rate: int = 24000,
) -> RequestOutput:
    """Build a terminal empty output when no downstream stage input exists."""
    completion = CompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop",
        stop_reason=None,
    )
    if final_output_type == "audio":
        completion.multimodal_output = {
            "audio": torch.zeros((0,), dtype=torch.float32),
            "sr": audio_sample_rate,
        }
    return RequestOutput(
        request_id=request_id,
        prompt=None,
        prompt_token_ids=[],
        prompt_logprobs=None,
        outputs=[completion],
        finished=True,
    )


def build_engine_core_request_from_tokens(
    request_id: str,
    prompt: dict[str, Any],
    params: SamplingParams | PoolingParams,
    arrival_time: float | None = None,
    model_config: ModelConfig | None = None,
    resumable: bool = False,
    mm_features: list | None = None,
) -> OmniEngineCoreRequest:
    """Build an OmniEngineCoreRequest directly from an OmniTokensPrompt."""
    if arrival_time is None:
        arrival_time = _time.time()

    prompt_token_ids = prompt.get("prompt_token_ids")
    prompt_embeds: torch.Tensor | None = prompt.get("prompt_embeds")
    # vLLM 0.34 types EngineCoreRequest.prompt_token_ids as a 32-bit int
    # ``np.ndarray`` at runtime (TokenBuffer asserts itemsize == 4); coerce
    # list prompts so /v1/run stage inputs round-trip through
    # ``msgspec.convert`` symmetrically (a decoded plain list fails the
    # ndarray field check).
    if isinstance(prompt_token_ids, list):
        prompt_token_ids = np.asarray(prompt_token_ids, dtype=np.int32)

    sampling_params = None
    pooling_params = None
    return_hidden_states = False
    if isinstance(params, SamplingParams):
        sampling_params = params.clone()
        extra_args = getattr(sampling_params, "extra_args", None)
        if isinstance(extra_args, dict) and extra_args.get("return_hidden_states"):
            # Lift the client-side extra_args opt-in onto the typed wire field
            # so the runner never inspects free-form extra_args.
            return_hidden_states = True
        if model_config is not None:
            remaining = model_config.max_model_len - length_from_prompt_token_ids_or_embeds(
                prompt_token_ids, prompt_embeds
            )
            if sampling_params.max_tokens is None:
                sampling_params.max_tokens = remaining
            # ``check_stop`` returns early while ``min_tokens`` is unmet, so a
            # min_tokens wider than the leftover context window never reaches
            # the length cap: the request stalls once the scheduler can grant
            # no further tokens. Stage prompts are built here, so clamp now.
            if sampling_params.min_tokens > remaining:
                sampling_params.min_tokens = max(0, remaining)
    else:
        pooling_params = params.clone()

    raw_additional_information = prompt.get("additional_information")
    model_intermediate_buffer = prompt.get("model_intermediate_buffer")
    wire_payload: dict[str, Any] | None = None
    if isinstance(raw_additional_information, dict):
        wire_payload = dict(raw_additional_information)
        # Deferred image/video stays on the original prompt for the orchestrator;
        # keep it off the wire, where PIL images and video arrays cannot be serialized.
        wire_payload.pop("deferred_multi_modal_data", None)
    additional_info_payload = serialize_additional_information(
        wire_payload,
        log_prefix=f"build_engine_core_request_from_tokens req={request_id}",
    )

    return OmniEngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=mm_features,
        sampling_params=sampling_params,
        pooling_params=pooling_params,
        arrival_time=arrival_time,
        lora_request=getattr(params, "lora_request", None),
        cache_salt=prompt.get("cache_salt"),
        data_parallel_rank=None,
        prompt_embeds=prompt_embeds,
        resumable=resumable,
        additional_information=additional_info_payload,
        model_intermediate_buffer=model_intermediate_buffer if isinstance(model_intermediate_buffer, dict) else None,
        return_hidden_states=return_hidden_states,
    )


def _attach_async_chunk_prewarm_payload(
    base_input: dict[str, Any],
    prompt: Any,
    stage_client: Any,
    request_id: str,
    stage_id: int,
) -> dict[str, Any] | None:
    """Add the stage's prewarm payload to its placeholder's additional_information.

    Keys are flat ``f"{ASYNC_CHUNK_PREWARM_NS}.{name}"`` so tensor values stay
    top-level tensors on the wire. ``prompt`` itself is never mutated.
    """
    payload_func = getattr(stage_client, "async_chunk_prewarm_payload_func", None)
    if not callable(payload_func):
        return None
    try:
        payload = payload_func(prompt)
    except Exception:
        # The stage still gets everything it needs with chunk 0.
        logger.warning(
            "[Orchestrator] req=%s stage=%s: async_chunk prewarm payload failed; submitting the placeholder without it",
            request_id,
            stage_id,
            exc_info=True,
        )
        return None
    if not isinstance(payload, dict) or not payload:
        return None
    additional_information = base_input.get("additional_information")
    base_input["additional_information"] = {
        **(additional_information if isinstance(additional_information, dict) else {}),
        **{f"{ASYNC_CHUNK_PREWARM_NS}.{key}": value for key, value in payload.items()},
    }
    return payload


def _update_stale_request_metadata(
    requests: list[OmniEngineCoreRequest], request_id: str, *, return_stage_payload: bool
) -> None:
    """Give requests built by an earlier request the new request's id, a fresh arrival time and payload routing."""
    arrival_time = _time.time()
    return_stage_payload_entry = AdditionalInformationEntry(scalar_data=return_stage_payload)
    for request in requests:
        request.request_id = request_id
        request.external_req_id = request_id
        request.arrival_time = arrival_time
        if request.additional_information is None:
            request.additional_information = AdditionalInformationPayload(entries={})
        # Written raw so the request's other tensors are not decoded.
        request.additional_information.entries[RETURN_STAGE_PAYLOAD_KEY] = return_stage_payload_entry


def stamp_stage_submit(req_state: OrchestratorRequestState, stage_id: int, *, refresh: bool) -> float:
    """Record a stage's submit clocks.

    ``stage_submit_ts`` stays wall time for published output messages. Generation
    elapsed uses the paired ``stage_submit_perf`` so it is on the same monotonic
    clock as diffusion ``scheduler_queue_wait_ms``. ``refresh`` starts a later
    segment; the first submit keeps the clocks already recorded.
    """
    if refresh or stage_id not in req_state.stage_submit_ts:
        req_state.stage_submit_ts[stage_id] = _time.time()
        req_state.stage_submit_perf[stage_id] = _time.perf_counter()
    return req_state.stage_submit_ts[stage_id]


def stamp_downstream_stage_submit(
    req_state: OrchestratorRequestState,
    stage_id: int,
    pool: object,
    *,
    already_submitted: bool,
    after_submit: bool,
) -> None:
    """Stamp a downstream stage around ``submit_initial`` / ``submit_update``.

    Diffusion stamps before enqueue so scheduler admission stays in the stage
    clock. LLM stamps after a successful submit so replica-selection wait is
    not counted as generation.
    """
    is_diffusion = getattr(pool, "stage_type", None) == "diffusion"
    if after_submit:
        if not is_diffusion:
            stamp_stage_submit(req_state, stage_id, refresh=True)
        return
    if is_diffusion:
        stamp_stage_submit(req_state, stage_id, refresh=already_submitted)


class SubmissionIdentity(NamedTuple):
    """Owner of an operation across an await, including the original duplex epoch and turn."""

    request_id: str
    token: object
    fence: object


@dataclass
class OrchestratorRequestState:
    """Per-request bookkeeping inside the Orchestrator."""

    _native_progress_enabled = True
    _resources_released = False

    request_id: str
    prompt: Any = None
    sampling_params_list: list[Any] = field(default_factory=list)
    final_stage_id: int = -1
    # Stage the request was admitted to; > 0 when the stages before it are bypassed.
    entry_stage_id: int = 0
    final_output_stage_ids: set[int] = field(default_factory=set)
    yield_stage_id: int | None = None
    yield_stage_output: OmniRequestOutput | None = None
    finished_final_output_stage_ids: set[int] = field(default_factory=set)
    finished_stage_ids: set[int] = field(default_factory=set)
    pending_final_output: OutputMessage | None = None

    # Wall-clock timestamp when the client-facing engine request was accepted.
    request_timestamp: float = 0.0

    # Wall-clock time the request was submitted to each stage. Output messages
    # publish this. Elapsed generation uses stage_submit_perf, not this value.
    stage_submit_ts: dict[int, float] = field(default_factory=dict)
    # perf_counter() at the same instant as stage_submit_ts. Paired so a wall-clock
    # step cannot disagree with the diffusion scheduler's monotonic queue wait.
    stage_submit_perf: dict[int, float] = field(default_factory=dict)
    mm_processor_kwargs: dict | None = None
    mm_features: list | None = None
    pd_prefill_multimodal_output: dict[str, Any] | None = None

    streaming: StreamingInputState = field(default_factory=lambda: StreamingInputState())

    # Per-request pipeline timing accumulator (milliseconds)
    pipeline_timings: dict[str, float] = field(default_factory=dict)
    # Event-driven central-dispatch residence accumulated until a stage
    # segment finishes and consumes the values into StageRequestStats.
    dispatch_wait_total_ms: dict[int, float] = field(default_factory=dict)
    dispatch_wait_max_ms: dict[int, float] = field(default_factory=dict)
    dispatch_batches: dict[int, int] = field(default_factory=dict)
    # A session-owned request's lifetime belongs to a session (duplex), not to
    # its own ``finished`` flag: no synthetic terminal on the client queue, no
    # client emission of stage-0 segment ends, no terminal re-forward, no
    # cleanup on finish. A swallowed final-stage request-end is routed through
    # intercept instead of ``output_async_queue``.
    session_owned: bool = False
    # Final-stage processed output kept ``finished=True`` through intercept.
    # Session raw-terminal fallback must not emit a second empty done.
    routed_final_finished: bool = False
    # Duplex sentence TTS already submitted this output. Do not also run the
    # legacy full-text handoff for the same stage result.
    skip_legacy_stage_forward: bool = False
    running_counter_registered: bool = False
    request_artifact_dirs: set[str] = field(default_factory=set)
    native_kv_transfer_id: str | None = None
    # First-frame delivery and final-stage outputs use different channels.
    upstream_first_audio: bool = False
    pending_upstream_first_audio: tuple[int, OmniEngineCoreOutput] | None = None
    pending_first_audio_outputs: list[tuple[int, int, Any]] = field(default_factory=list)
    trace: RequestTrace | None = None


@dataclass
class StreamingSegmentState:
    """Streaming segment-boundary state for one stage of a request.

    Every stage of a multi-stage pipeline reaches its own segment boundaries
    independently, so this is tracked per stage rather than per request.
    """

    # Flag of segment of streaming input finished
    finished: bool = False
    # Tokens from the current raw segment boundary. The vLLM output processor
    # does not guarantee that EngineCoreOutput.new_token_ids survives on the
    # processed RequestOutput used by the routing layer.
    token_ids: list[int] = field(default_factory=list)
    output_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamingInputState:
    # Flag of streaming input request
    enabled: bool = False
    # Keyed by stage. ``_orchestration_loop`` records a boundary per stage poll
    # into this one ``req_state``, while every consumer reads it for a specific
    # ``stage_id``, so a flat slot is only correct as long as each read happens in
    # the same iteration as its own stage's write. It is not for a stage that
    # never records one (the ``poll_diffusion_output`` branch reaches
    # ``_handle_processed_outputs`` without the raw-output loop) or for any
    # consumer reading outside the writing iteration.
    segments: dict[int, StreamingSegmentState] = field(default_factory=dict)
    # Streaming update prompt length. NOT stage-keyed: its only consumer reads it
    # through the streaming context on the stage-input-bridge path, not by stage
    # id. Do not assume the rest of this struct is stage-safe.
    new_prompt_len_snapshot: int | None = None
    # Model/bridge-specific runtime states (e.g., thinker->talker)
    bridge_states: dict[str, Any] = field(default_factory=dict)
    # Synchronous stage-transition capability installed by the orchestrator
    # while the downstream input processor consumes upstream token output.
    source_token_decoder: Callable[..., str] | None = None

    def segment(self, stage_id: int | None) -> StreamingSegmentState:
        """Return ``stage_id``'s segment state, or a fresh empty one if unreported.

        Fresh rather than shared: ``output_metadata`` is handed out by reference.
        """
        segment = self.segments.get(stage_id) if stage_id is not None else None
        return segment if segment is not None else StreamingSegmentState()


def _without_per_sample_kv_count(params: Any) -> Any:
    """Drop a client-supplied per-sample KV count; only the orchestrator sets it."""
    extra_args = getattr(params, "extra_args", None)
    if not extra_args or PER_SAMPLE_KV_COUNT_KEY not in extra_args:
        return params
    params = copy.copy(params)
    params.extra_args = {key: value for key, value in extra_args.items() if key != PER_SAMPLE_KV_COUNT_KEY}
    return params


class OrchestratorBase:
    """Stage-management loop shared by the turn-based and duplex orchestrators.

    Runs inside a background thread's asyncio event loop. Subclasses fill the
    template seams (``_dispatch_message``, ``_background_tasks``,
    ``_shutdown_extensions``, ``_on_stage_submitted``, ``_intercept_stage_output``,
    ``_handle_forward_failure``, ``_cleanup_request_ids``).
    """

    # Class-level defaults so tests that bypass __init__ via object.__new__
    # don't AttributeError when transfer / counter emit paths access them.
    weight_sharing: SharingRuntime | None = None
    _shared_requests: SharedRequestQueue | None = None
    _running_counter: OmniRequestCounter | None = None
    _engines_waiting_counter: OmniRequestCounter | None = None
    _transfer_emitter: Any = None
    _prom_metrics: Any = None
    _stat_logger: OmniPrometheusStatLogger | None = None
    _orch_monitor: OrchestratorMonitorBase = _NULL_ORCH_MONITOR
    collect_stage_metrics: bool = True
    tracer: Tracer | None = None
    _dit_load_state: DitLoadState | None = None
    _dit_load_aware: bool = False
    _dit_load_fail_count: dict[tuple[int, int], int] | None = None
    _DIT_LOAD_POLL_INTERVAL_S: float = 0.01
    _DIT_LOAD_EVICT_THRESHOLD: int = 5
    _native_registry: Any = None
    _output_sequence: int | None = None
    _native_graph_cls: Any = None
    _route_policy: Any = PythonGraphPolicy
    _native_graph: tuple[Any, int, Any] | None = None
    _native_lifecycle: Any = None
    _native_abort_latches: dict[str, list[asyncio.Future[None]]] | None = None
    _aborting_outputs: dict[object, dict[str, OrchestratorRequestState]] | None = None

    def __init__(
        self,
        request_async_queue: janus.AsyncQueue[EngineQueueMessage],
        output_async_queue: OutputQueueWriter,
        rpc_async_queue: janus.AsyncQueue[EngineQueueMessage],
        stage_pools: list[StagePool],
        *,
        stage_metadata: list[StageMetadata],
        async_chunk: bool = False,
        pd_config: dict[str, Any] | None = None,
        membership_controller: MembershipController | None = None,
        running_counter: OmniRequestCounter | None = None,
        engines_waiting_counter: OmniRequestCounter | None = None,
        transfer_emitter: Any = None,
        prom_metrics: Any = None,
        log_stats: bool = False,
        collect_stage_metrics: bool = True,
        enable_orch_monitor: bool = False,
        tracer: Tracer | None = None,
        dit_load_aware_config: list[dict[str, Any]] | None = None,
    ) -> None:
        native = native_control()
        self._native_control = native
        self._native_graph_cls = native.GraphPolicy if native is not None else None
        self._route_policy = self._native_graph_cls or PythonGraphPolicy
        self._native_lifecycle = native.LifecyclePolicy() if native is not None else None
        self.tracer = tracer
        self.request_async_queue = request_async_queue
        self.output_async_queue = output_async_queue
        self.rpc_async_queue = rpc_async_queue
        self._interaction_queue: asyncio.Queue[
            tuple[InteractionMessage, tuple[OrchestratorRequestState | None, SubmissionIdentity]]
        ] = asyncio.Queue(maxsize=64)

        self.async_chunk = bool(async_chunk)
        self.num_stages = len(stage_pools)
        self.stage_pools: list[StagePool] = stage_pools
        self.stage_metadata = stage_metadata
        self.log_stats = log_stats
        if log_stats and not collect_stage_metrics:
            raise ValueError("log_stats=True requires collect_stage_metrics=True")
        self.collect_stage_metrics = collect_stage_metrics
        for pool in self.stage_pools:
            pool.collect_stage_metrics = collect_stage_metrics
        self._prom_metrics = prom_metrics
        self._stage_replica_waiting: dict[tuple[int, int], int] = {}
        self._orch_monitor = create_orch_monitor(
            enabled=enable_orch_monitor,
            replica_sampler=self._sample_replica_metrics,
        )
        for stage_id, pool in enumerate(self.stage_pools):
            for replica_id in pool.available_replica_ids():
                self._orch_monitor.register_replica(stage_id, replica_id)

        # PD disaggregation state
        self._pd_pair: tuple[int, int] | None = None
        self._pd_bootstrap_addr: str | None = None
        self._pd_prefill_engine_id: str | None = None
        self._pd_kv_params: dict[str, Any] = {}
        if pd_config is not None:
            self._pd_pair = pd_config.get("pd_pair")
            self._pd_bootstrap_addr = pd_config.get("bootstrap_addr")
            self._pd_prefill_engine_id = pd_config.get("prefill_engine_id")
        self._native_registry = native.RequestRegistry() if native is not None else None
        self._native_abort_latches = {} if native is not None else None
        self.request_states: dict[str, OrchestratorRequestState] = (
            self._native_registry if self._native_registry is not None else {}
        )
        self._init_metrics_state(
            stage_pools,
            running_counter,
            transfer_emitter,
            engines_waiting_counter=engines_waiting_counter,
            log_stats=log_stats,
        )

        self._cfg_tracker = CfgCompanionTracker()
        self._stage_input_processors: dict[int, Any] = {}
        self._prompt_processing_lock = threading.RLock()
        self._stage_input_submission_locks: dict[int, asyncio.Lock] = {}

        self._shutdown_event = asyncio.Event()
        self._stages_shutdown = False
        self._event_driven_orch = _event_driven_orch_enabled()

        # Distributed membership (optional, injected by DistStageRuntime)
        self._dit_load_aware = dit_load_aware_config is not None
        self._dtps_pairs: list[dict[str, Any]] = dit_load_aware_config or []
        self._dit_load_dirty_pairs: set[int] = set()
        if self._dit_load_aware:
            self._dit_load_state = DitLoadState()
            self._dit_load_fail_count: dict[tuple[int, int], int] = {}

        self._membership = membership_controller

    def _init_metrics_state(
        self,
        stage_pools: list[StagePool],
        running_counter: OmniRequestCounter | None,
        transfer_emitter: Any,
        engines_waiting_counter: OmniRequestCounter | None = None,
        log_stats: bool = False,
    ) -> None:
        """Wire up all metric-related orchestrator state.

        Sets ``self._running_counter`` and ``self._transfer_emitter``
        (both optional, used by request-add / forward paths), builds the
        ``(stage_id, replica_id) ↔ engine_idx`` lookup used at record() time,
        and best-effort constructs the ``OmniPrometheusStatLogger`` wrap
        that exposes ~37 upstream ``vllm:*`` families with per-(stage,
        replica) labels. Failure to build the wrap is logged and metrics
        are simply disabled — orchestrator construction continues so unit
        tests with a minimal ``vllm_config`` still pass.

        ``log_stats=False`` short-circuits the wrap entirely so the
        ~65 upstream ``vllm:*`` families are not registered in the
        Prometheus default registry at all. The per-step record() path
        already no-ops on ``scheduler_stats is None`` (which is what
        the upstream scheduler returns when its own log_stats is False),
        so this gate is mainly to keep the ``/metrics`` surface clean
        when the user did not request stats. When stats are enabled, record()
        must still receive IterationStats even on ticks where scheduler_stats
        is None; upstream PrometheusStatLogger records token/request metrics
        from iteration_stats independently of scheduler gauges.
        """
        self._running_counter = running_counter
        self._engines_waiting_counter = engines_waiting_counter
        self._transfer_emitter = transfer_emitter

        # Flat engine_idx ↔ (stage, replica) maps. The reverse map is
        # consulted at record() time to translate the orchestrator's
        # (stage_id, replica_id) loop variables into an engine_idx the
        # underlying PrometheusStatLogger can address.
        stage_replica_map: dict[int, tuple[str, str]] = {}
        self._stage_replica_to_engine_idx: dict[tuple[int, int], int] = {}
        flat_idx = 0
        for stage_id, pool in enumerate(stage_pools):
            for replica_id in range(pool.num_replicas):
                stage_replica_map[flat_idx] = (str(stage_id), str(replica_id))
                self._stage_replica_to_engine_idx[(stage_id, replica_id)] = flat_idx
                flat_idx += 1

        if not log_stats:
            self._stat_logger = None
            return

        vllm_config_for_stats = next(
            (p.stage_vllm_config for p in stage_pools if p.stage_vllm_config is not None),
            None,
        )
        if vllm_config_for_stats is None:
            self._stat_logger = None
            return
        try:
            self._stat_logger = OmniPrometheusStatLogger(
                vllm_config=vllm_config_for_stats,
                stage_replica_map=stage_replica_map,
            )
        except Exception:
            # Minimal vllm_config in unit-test contexts can lack fields the
            # upstream PrometheusStatLogger expects. Skip wrap rather than
            # break orchestrator construction.
            logger.exception("[Orchestrator] OmniPrometheusStatLogger init failed; metrics wrap disabled")
            self._stat_logger = None

    async def run(self) -> None:
        """Run the Python scheduler."""
        await self._serve()

    async def _serve(self) -> None:
        """Bind both scheduler lanes to the engine's queues and scoped resources."""
        logger.info("[Orchestrator] Starting event loop")

        if self.weight_sharing is not None:
            self._shared_requests = SharedRequestQueue(self.weight_sharing)

        request_task = asyncio.create_task(self._request_handler(), name="orchestrator-request-handler")
        output_task = asyncio.create_task(
            self._orchestration_output_handler(),
            name="orchestrator-stage-output-handler",
        )

        # Start membership watcher if distributed mode is active.
        membership_watcher: asyncio.Task[None] | None = None
        if self._membership is not None:

            async def cleanup_member_requests(ids: list[str]) -> None:
                await self._cleanup_request_ids(ids, abort=True, trace_error="replica_removed")

            self._membership.install_membership_handlers(
                output_queue=self.output_async_queue,
                cleanup_callback=cleanup_member_requests,
                replica_removed_callback=self._handle_replica_removed,
                replica_added_callback=self._publish_replica_post_warmup_memory,
            )
            membership_watcher = self._membership.start()

        tasks = [request_task, output_task]
        if self.weight_sharing is not None:
            assert self._shared_requests is not None
            tasks.append(
                asyncio.create_task(self.weight_sharing.monitor(self._shutdown_event), name="weight-sharing-health")
            )
            tasks.append(
                asyncio.create_task(
                    self._shared_requests.run(self._dispatch_message, self._shutdown_event),
                    name="shared-request-admission",
                )
            )
        for index, coro in enumerate(self._background_tasks()):
            tasks.append(asyncio.create_task(coro, name=f"orchestrator-background-{index}"))
        if membership_watcher is not None:
            tasks.append(membership_watcher)

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            raise
        except EngineDeadError as e:
            # The orchestration loop isolates per-replica EngineDeadError
            # (evict + continue), so this only fires if one escapes outside the
            # poll handler (e.g. from output post-processing). Treat it as a
            # teardown signal and let the finally block clean up; do not re-raise.
            logger.info("[Orchestrator] Engine dead, shutting down: %s", e)
            # Unblock any collective_rpc callers waiting on rpc_async_queue
            # instead of leaving them to hit their own timeout.
            await self.rpc_async_queue.put(
                ErrorMessage(
                    error=str(e) or "Stage engine died",
                    fatal=True,
                )
            )
        except Exception:
            logger.exception("[Orchestrator] Fatal error in orchestrator tasks")
            raise
        finally:
            self._shutdown_event.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            try:
                await asyncio.gather(*tasks, return_exceptions=True)
            except Exception:
                pass
            for state in self.request_states.values():
                if state.trace is not None:
                    try:
                        state.trace.fail("engine_shutdown")
                        state.trace.end("error")
                    except Exception:
                        logger.exception("[Orchestrator] Failed to finalize trace for %s", state.request_id)
                    finally:
                        state.trace = None
            await self._shutdown_extensions()

            if self._membership is not None:
                await self._membership.drain_tasks(timeout=10.0)
                self._membership.shutdown()

            self._orch_monitor.flush()
            if self.weight_sharing is not None:
                if self._shared_requests is not None:
                    self._discard_shared_requests(list(self._shared_requests.pending))
                # Request handlers have stopped before shared views are detached.
                try:
                    await self.weight_sharing.close()
                finally:
                    # SharingRuntime owns consumer-first termination. Never fall
                    # through to independent pool shutdown after a failed close.
                    self._stages_shutdown = True
            else:
                self._shutdown_stages()

            if self._native_registry is None:
                loop = asyncio.get_running_loop()
                pending = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task() and not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

    async def publish_stage_post_warmup_memory(self) -> None:
        if self._stat_logger is None:
            return

        await asyncio.gather(
            *(
                self._publish_replica_post_warmup_memory(pool.stage_id, replica_id, client)
                for pool in self.stage_pools
                for replica_id in pool.live_replica_ids()
                if (client := pool.clients[replica_id]) is not None
            )
        )

    async def _publish_replica_post_warmup_memory(
        self, stage_id: int, replica_id: int, client: StagePoolClient
    ) -> None:
        pool = self.stage_pools[stage_id]
        if (
            self._stages_shutdown
            or self._stat_logger is None
            or pool.stage_vllm_config is None
            or pool.clients[replica_id] is not client
        ):
            return
        worker_results = await pool.collective_rpc(
            replica_id=replica_id,
            method="get_stage_post_warmup_memory_stats",
        )
        # A late reply after shutdown or detach must not recreate removed
        # series or overwrite a replacement in the same replica slot.
        if self._stages_shutdown or pool.clients[replica_id] is not client or not isinstance(worker_results, list):
            return
        snapshot = next(
            (
                result
                for result in worker_results
                if isinstance(result, dict)
                and result.get("allocated_bytes") is not None
                and result.get("reserved_bytes") is not None
            ),
            None,
        )
        if snapshot is None:
            return
        self._stat_logger.record_stage_post_warmup_memory(
            StagePostWarmupMemoryStats(
                allocated_bytes=snapshot["allocated_bytes"],
                reserved_bytes=snapshot["reserved_bytes"],
            ),
            engine_idx=self._get_replica_engine_idx(stage_id, replica_id),
        )

    def _get_replica_engine_idx(self, stage_id: int, replica_id: int) -> int:
        key = (stage_id, replica_id)
        if key not in self._stage_replica_to_engine_idx:
            engine_idx = len(self._stage_replica_to_engine_idx)
            if self._stat_logger is not None:
                self._stat_logger.register_replica(engine_idx, str(stage_id), str(replica_id))
            self._stage_replica_to_engine_idx[key] = engine_idx
        return self._stage_replica_to_engine_idx[key]

    # ---- Request handling ----

    async def _request_handler(self) -> None:
        """Read messages from the main thread via request_async_queue."""
        while True:
            msg = await self.request_async_queue.get()
            msg_type = msg.type

            if self.weight_sharing is not None and self.weight_sharing.state != "READY":
                raise RuntimeError("sharing group is unavailable; stopping request admission")
            if self._shared_requests is not None and self._shared_requests.enqueue(msg):
                continue
            if self._shared_requests is not None and isinstance(msg, AddCompanionRequestMessage):
                async with self._shared_requests.submission(msg.parent_id) as allowed:
                    if allowed:
                        await self._dispatch_message(msg)
                continue
            if await self._dispatch_message(msg):
                continue
            if msg_type == "abort":
                await self._handle_abort(msg)
            elif msg_type == "collective_rpc":
                await self._handle_collective_rpc(msg)
            elif isinstance(msg, RegisterRemoteReplicaMessage):
                if self._membership is not None:
                    await self._membership.handle_register(msg.stage_id, msg.replica_id)
                    self._orch_monitor.register_replica(msg.stage_id, msg.replica_id)
            elif isinstance(msg, UnregisterRemoteReplicaMessage):
                if self._membership is not None:
                    await self._membership.handle_unregister(msg.stage_id, msg.input_addr)
            elif isinstance(msg, ShutdownRequestMessage):
                logger.info("[Orchestrator] Received shutdown signal")
                self._shutdown_event.set()
                # Pre-mark stage clients as shutting down to prevent
                # proc_monitor daemon threads from flagging normal
                # process exit as EngineDeadError during teardown.
                for pool in self.stage_pools:
                    for client in pool.clients:
                        if client is not None and hasattr(client, "_shutting_down"):
                            client._shutting_down = True
                # Stage teardown runs once in run()'s finally after the
                # orchestration loop observes _shutdown_event and exits.
                break
            else:
                logger.warning("[Orchestrator] Unknown message type: %s", msg_type)

    # ---- Template seams filled by the turn-based / duplex subclasses ----

    async def _dispatch_message(self, msg: EngineQueueMessage) -> bool:
        """Handle a subclass-specific request-queue message; return True when consumed."""
        del msg
        return False

    def _background_tasks(self) -> list[Coroutine[Any, Any, None]]:
        """Extra coroutines gathered with the request/output handlers in ``run()``."""
        if self._dit_load_aware:
            return [self._dit_load_poll_loop()]
        return []

    async def _shutdown_extensions(self) -> None:
        """Runs in ``run()``'s ``finally`` after task cancellation, before membership drain."""

    def _session_route(self, stage_id: int, req_state: OrchestratorRequestState) -> int | None:
        """Return a required replica, if any, without changing request bindings."""
        return None

    def _on_stage_submitted(
        self,
        stage_id: int,
        request_id: str,
        replica_id: int,
        req_state: OrchestratorRequestState,
    ) -> None:
        """Called after every successful ``submit_initial`` / ``submit_update``."""
        del stage_id, request_id, replica_id, req_state

    async def _intercept_stage_output(
        self,
        stage_id: int,
        replica_id: int,
        output: Any,
        req_state: OrchestratorRequestState,
        stage_metrics: Any,
        submit_ts: float | None,
    ) -> bool:
        """Offer a processed output to the subclass before forwarding.

        Return True when the output must not be forwarded to the next stage
        (the subclass consumed it). Client emission for session-owned requests
        is already suppressed by ``OrchestratorRequestState.session_owned``.
        """
        del stage_id, replica_id, output, req_state, stage_metrics, submit_ts
        return False

    async def _handle_forward_failure(
        self,
        req_id: str,
        next_stage_id: int,
        req_state: OrchestratorRequestState,
        exc: BaseException,
    ) -> bool:
        """Return True when a next-stage input-processing failure was absorbed (else it re-raises)."""
        del req_id, next_stage_id, req_state, exc
        return False

    async def _handle_abort(self, msg: AbortRequestMessage) -> None:
        """Handle an abort message from the main thread.

        When ``msg.rpc_id`` is set, emit :class:`AbortResultMessage` after
        stage aborts, binding release, and request cleanup complete so the
        caller can await acknowledgment. Fire-and-forget aborts omit rpc_id.

        AR final-stage abort outputs (partial tokens) are attached to the
        result message when ``rpc_id`` is set, or enqueued on
        ``output_async_queue`` for fire-and-forget aborts.
        """
        request_ids = msg.request_ids
        error: str | None = None
        abort_outputs: list[OutputMessage] = []
        try:
            # _cleanup_request_ids is CFG-aware: it expands aborted parents to
            # their companions and fails a deferred parent whose companion is
            # aborted before its output arrived.
            abort_outputs = await self._cleanup_request_ids(list(request_ids), abort=True)
            logger.info("[Orchestrator] Aborted request(s) %s", request_ids)
        except Exception as exc:
            error = str(exc)
            logger.exception("[Orchestrator] Abort failed for request(s) %s", request_ids)
            if msg.rpc_id is None:
                raise
        if msg.rpc_id is not None:
            # Always emit a result when rpc_id is set so CorrelatedRpcClient
            # waiters are unblocked even on failure.
            await self.rpc_async_queue.put(
                AbortResultMessage(
                    rpc_id=msg.rpc_id,
                    success=error is None,
                    error=error,
                    abort_outputs=abort_outputs or None,
                )
            )
        elif abort_outputs:
            for output_msg in abort_outputs:
                await self.output_async_queue.put(output_msg)

    async def _abort_request_ids(
        self,
        request_ids: list[str],
        generations: dict[str, int | None] | None = None,
    ) -> list[OutputMessage]:
        """Forward abort requests to all stage pools.

        Collects final-stage AR abort outputs (partial tokens) while request
        state is still available for stage-id filtering. Diffusion pools do
        not contribute abort outputs.

        With the native request registry each id is fenced by its registry
        generation (``generations``, captured here when omitted; ``None`` for
        an unregistered id). Once a pool await lets another registration
        replace or retire an id, later pools neither abort nor release it and
        its collected outputs are dropped, so the replacement keeps its
        bindings and never receives the old request's partial tokens.
        """
        if not request_ids:
            return []
        registry = getattr(self, "_native_registry", None)
        if registry is not None and generations is None:
            generations = {rid: registry.generation(rid) for rid in request_ids}
        fence = generations if registry is not None else None

        def current(ids: list[str]) -> list[str]:
            if fence is None or registry is None:
                return ids
            return [rid for rid in ids if registry.generation(rid) == fence.get(rid)]

        policy = self._native_graph_cls
        abort_outputs: list[OutputMessage] = []
        for pool in self.stage_pools:
            stage_outputs = await pool.abort_requests(current(request_ids)) or []
            live_ids = current(request_ids)
            if policy is not None:
                collects_outputs = policy.collects_abort_outputs(
                    final_output=bool(getattr(pool, "final_output", False)),
                    stage_type=getattr(pool, "stage_type", None),
                )
            else:
                collects_outputs = (
                    bool(getattr(pool, "final_output", False)) and getattr(pool, "stage_type", None) != "diffusion"
                )
            if collects_outputs:
                final_output_type = getattr(pool.stage_client, "final_output_type", None) or "text"
                for orch_req_id, request_output in stage_outputs:
                    req_state = self.request_states.get(orch_req_id)
                    if req_state is None:
                        continue
                    if policy is not None:
                        if not policy.abort_output_targets(req_state, stage_id=pool.stage_id):
                            continue
                    else:
                        final_stage_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
                        if pool.stage_id not in final_stage_ids:
                            continue
                    engine_output = OmniRequestOutput.from_stage_output(
                        request_output,
                        request_id=orch_req_id,
                        finished=True,
                        stage_id=pool.stage_id,
                        replica_id=pool.get_bound_replica_id(orch_req_id),
                        final_output_type=final_output_type,
                    )
                    abort_outputs.append(
                        OutputMessage(
                            request_id=orch_req_id,
                            stage_id=pool.stage_id,
                            replica_id=pool.get_bound_replica_id(orch_req_id),
                            engine_outputs=engine_output,
                            metrics=None,
                            finished=False,
                            stage_submit_ts=req_state.stage_submit_ts.get(pool.stage_id),
                        )
                    )
            pool.release_bindings(live_ids)
        if fence is not None:
            live = set(current(request_ids))
            abort_outputs = [output_msg for output_msg in abort_outputs if output_msg.request_id in live]
        if policy is not None:
            terminal_flags = policy.terminal_abort_flags([output_msg.request_id for output_msg in abort_outputs])
            for output_msg, terminal in zip(abort_outputs, terminal_flags, strict=True):
                output_msg.finished = terminal
            return abort_outputs
        last_index_by_req: dict[str, int] = {}
        for index, output_msg in enumerate(abort_outputs):
            last_index_by_req[output_msg.request_id] = index
        for index, output_msg in enumerate(abort_outputs):
            output_msg.finished = index == last_index_by_req[output_msg.request_id]
        return abort_outputs

    def _release_stage_transfer_resources(self, request_ids: list[str]) -> None:
        """Drop each stage's inter-stage transfer resources for finished requests.

        This is the only point that knows every stage is done with the request,
        so it is the only safe place to reclaim segments a consumer never
        drained. Queued rather than awaited: reclaim is best-effort and must
        not add RPC latency to request teardown. Each stage pool batches the
        release per replica, so a burst of completions costs a few RPCs and a
        hung replica delays only its own batches.
        """
        if not request_ids:
            return
        for pool in self.stage_pools:
            pool.schedule_release_request_resources(request_ids)

    def _release_request_bindings(self, request_ids: list[str]) -> None:
        """Release all stage-local route bindings for the given request ids."""
        for pool in self.stage_pools:
            pool.release_bindings(request_ids)

    async def _handle_collective_rpc(self, msg: CollectiveRPCRequestMessage) -> None:
        """Handle a control-plane RPC request from the main thread."""
        rpc_id = msg.rpc_id
        method = msg.method
        timeout = msg.timeout
        args = tuple(msg.args)
        kwargs = dict(msg.kwargs or {})
        requested_stage_ids = msg.stage_ids

        if self.weight_sharing is not None and method not in (
            "check_health",
            "get_memory_usage",
            "get_post_warmup_memory",
        ):
            # Arbitrary administrative worker methods can replace shared storage
            # or bypass its lifetime. Internal lifecycle RPCs use stage clients.
            await self.rpc_async_queue.put(
                CollectiveRPCResultMessage(
                    rpc_id=rpc_id,
                    method=method,
                    stage_ids=list(range(self.num_stages)),
                    results=[
                        {"supported": False, "error": "administrative mutation is disabled while weights are shared"}
                        for _ in self.stage_pools
                    ],
                )
            )
            return

        target_pools: list[StagePool] = []
        if requested_stage_ids is None:
            target_pools.extend(self.stage_pools)
        else:
            for lid in requested_stage_ids:
                if not (0 <= lid < self.num_stages):
                    logger.warning("[Orchestrator] collective_rpc: ignoring invalid stage_id %s", lid)
                    continue
                target_pools.append(self.stage_pools[lid])

        if method in ("reload_weights", "reset_weights"):
            targets = {pool.stage_id for pool in target_pools}
            for pool in self.stage_pools:
                error = await pool.prepare_first_frame_weight_change(targets, bool(self.request_states), timeout)
                if error is not None:
                    rejected_ids = [target.stage_id for target in target_pools for _ in target.live_replica_ids()]
                    await self.rpc_async_queue.put(
                        CollectiveRPCResultMessage(
                            rpc_id=rpc_id,
                            method=method,
                            stage_ids=rejected_ids,
                            results=[{"supported": False, "error": error} for _ in rejected_ids],
                        )
                    )
                    return

        results: list[Any] = []
        stage_ids: list[int] = []
        for pool in target_pools:
            clear_sender = pool.stage_type != "diffusion" and (
                method in ("reset_mm_cache", "sleep", "release_kv_cache_memory")
                or (method == "pause_scheduler" and kwargs.get("clear_cache", args[1] if len(args) > 1 else True))
            )
            for replica_id in pool.live_replica_ids():
                try:
                    if clear_sender:
                        processor = self._stage_input_processors.get(pool.stage_id)
                        if processor is not None:
                            clear = processor.renderer.clear_mm_cache_async()
                            if timeout is None:
                                await clear
                            else:
                                await asyncio.wait_for(clear, timeout=timeout)
                        clear_sender = False
                    stage_result = await pool.collective_rpc(
                        replica_id=replica_id,
                        method=method,
                        timeout=timeout,
                        args=args,
                        kwargs=kwargs,
                    )
                except Exception as exc:
                    if (
                        method not in ("pause_scheduler", "resume_scheduler")
                        and method not in StagePool._CACHE_RESET_METHODS
                    ):
                        raise
                    # Administrative failures must reach the caller without
                    # terminating unrelated stages. _engine_core_rpc raises
                    # on this result; remaining replicas still receive the RPC.
                    stage_result = {"supported": False, "error": f"{type(exc).__name__}: {exc}"}
                stage_ids.append(pool.stage_id)
                results.append(stage_result)

        await self.rpc_async_queue.put(
            CollectiveRPCResultMessage(
                rpc_id=rpc_id,
                method=method,
                stage_ids=stage_ids,
                results=results,
            )
        )

    # ---- Orchestration loop ----

    def _sample_replica_metrics(self) -> dict[str, tuple[int, int]]:
        samples: dict[str, tuple[int, int]] = {}
        for stage_id, pool in enumerate(self.stage_pools):
            for replica_id in pool.live_replica_ids():
                key = replica_key(stage_id, replica_id)
                samples[key] = pool.replica_monitor_sample(replica_id)
        return samples

    def _record_dispatch_residence(
        self,
        stage_id: int,
        outputs: list[object],
        wait_ms: float,
        raw_terminal_request_ids: set[str] | None = None,
    ) -> None:
        """Attribute one ready-queue residence sample to each request in a batch."""
        request_ids = {str(request_id) for request_id in (raw_terminal_request_ids or ())}
        for output in outputs:
            request_id = getattr(output, "request_id", None)
            if request_id is None:
                continue
            request_ids.add(str(request_id))

        wait_ms = max(float(wait_ms), 0.0)
        for request_id in request_ids:
            req_state = self.request_states.get(request_id)
            if req_state is None:
                continue
            req_state.dispatch_wait_total_ms[stage_id] = req_state.dispatch_wait_total_ms.get(stage_id, 0.0) + wait_ms
            req_state.dispatch_wait_max_ms[stage_id] = max(req_state.dispatch_wait_max_ms.get(stage_id, 0.0), wait_ms)
            req_state.dispatch_batches[stage_id] = req_state.dispatch_batches.get(stage_id, 0) + 1

    async def _orchestration_output_handler(self) -> None:
        """Poll all stages, handle transfers, send final outputs to main."""
        try:
            if self._event_driven_orch:
                await self._orchestration_loop_event_driven()
            else:
                await self._orchestration_loop()
        except asyncio.CancelledError:
            logger.debug("[Orchestrator] _orchestration_output_handler cancelled")
            return

    async def _process_llm_stage_outputs(
        self,
        stage_id: int,
        replica_id: int,
        raw_outputs: Any,
        raw_terminal_request_ids: set[str],
    ) -> list[Any]:
        """Process one raw LLM poll result; returns processed request outputs.

        Shared by the legacy poll loop and the event-driven dispatcher so both
        run the exact same per-output handling. Callers own the
        ``EngineDeadError`` catch, since eviction needs the replica id, and
        supply ``raw_terminal_request_ids`` — the per-poll accumulator this
        fills for the caller to drain through
        ``_finish_raw_terminal_requests`` once routing is done.
        """
        pool = self.stage_pools[stage_id]
        await self._route_upstream_first_audio(stage_id, replica_id, raw_outputs)
        await self._handle_kv_ready_raw_outputs(stage_id, raw_outputs)
        reported_session_errors: set[str] = set()

        for eco in raw_outputs.outputs:
            mm_cache_miss_hashes = getattr(eco, "mm_cache_miss_hashes", None)
            if mm_cache_miss_hashes and stage_id != 0:
                await asyncio.to_thread(self._invalidate_stage_mm_cache, stage_id, mm_cache_miss_hashes)
            # Emit kv_wait_s before _handle_kv_ready_raw_outputs'
            # async_chunk early-return so it lands in all modes.
            kv_params = getattr(eco, "kv_transfer_params", None)
            if (
                self._prom_metrics is not None
                and isinstance(kv_params, dict)
                and (kv_wait_s := kv_params.get("kv_wait_s")) is not None
            ):
                self._prom_metrics.observe_kv_wait(
                    kv_params.get("connector_type") or "unknown",
                    float(kv_wait_s),
                )
            request_id = getattr(eco, "request_id", None)
            if self._superseded(request_id, stage_id):
                if mm_cache_miss_hashes and stage_id == 0:
                    await self.output_async_queue.put(
                        MMCacheInvalidationMessage(mm_cache_miss_hashes=mm_cache_miss_hashes)
                    )
                continue
            req_state = self.request_states.get(request_id) if request_id is not None else None
            if req_state is None and getattr(eco, "finish_reason", None) == FinishReason.ERROR:
                # A failed sample of an n > 1 request fails the request, through the error branch below.
                parent_id = pool.parallel_sample_parent_id(request_id) if request_id is not None else None
                req_state = self.request_states.get(parent_id) if parent_id is not None else None
                if req_state is not None and (getattr(eco, "is_segment_finished", False) or req_state.session_owned):
                    req_state = None
            if req_state is None:
                # Stage 0's sender lives on the frontend. Deliver its cache
                # feedback even after cancellation; consumers may drop the error
                # only after the engine has invalidated those stale entries.
                if mm_cache_miss_hashes and stage_id == 0:
                    await self.output_async_queue.put(
                        ErrorMessage(
                            request_id=request_id,
                            stage_id=stage_id,
                            error="Multi-modal processor cache miss.",
                            mm_cache_miss_hashes=mm_cache_miss_hashes,
                        )
                    )
                continue

            segment_finished = bool(getattr(eco, "is_segment_finished", False))

            # A non-session ERROR is fatal to the whole request. Handle it
            # before normal terminal routing so it reaches the client once.
            # Cleanup pops the output-processor entry, so process_outputs will
            # not see this output. Prefer RequestError.message: a paused engine
            # sets error and leaves stop_reason unset.
            if (
                getattr(eco, "finish_reason", None) == FinishReason.ERROR
                and not segment_finished
                and not req_state.session_owned
            ):
                reason, error_type = _stage_request_error_text(eco, "Stage request failed")
                if mm_cache_miss_hashes:
                    reason = "Multi-modal processor cache miss. Please retry the request."
                    error_type = None
                if error_type is None:
                    await self._handle_stage_error(stage_id, eco, error=reason, request_id=req_state.request_id)
                else:
                    await self._handle_stage_error(
                        stage_id,
                        eco,
                        error=reason,
                        error_type=error_type,
                        request_id=req_state.request_id,
                    )
                continue

            # Only streaming requests maintain the per-stage segment snapshot.
            if req_state.streaming.enabled:
                raw_mm = self._completion_multimodal_output(eco, None)
                output_metadata = dict(raw_mm) if segment_finished and isinstance(raw_mm, dict) else {}
                if stage_id == 0 and req_state.session_owned:
                    # Preserve the first nonempty prefill identity until this unit's
                    # terminal decode. Batched steps can republish another append's
                    # payload, and MRv2 Thinkers carry the ID only in pooling_output.
                    input_key = "meta.duplex_input_item_id_utf8"
                    previous = req_state.streaming.segment(stage_id)
                    input_item_id = None if previous.finished else previous.output_metadata.get(input_key)
                    if input_item_id is None:
                        for channel in (raw_mm, getattr(eco, "pooling_output", None)):
                            candidate = channel.get(input_key) if isinstance(channel, dict) else None
                            if isinstance(candidate, torch.Tensor) and candidate.numel():
                                input_item_id = candidate
                                break
                    if input_item_id is not None:
                        output_metadata[input_key] = input_item_id
                    if segment_finished or getattr(eco, "finish_reason", None) is not None:
                        generation_tokens = getattr(eco, "num_generation_tokens", None)
                        if generation_tokens is not None:
                            output_metadata["segment_output_token_count"] = generation_tokens
                req_state.streaming.segments[stage_id] = StreamingSegmentState(
                    finished=segment_finished,
                    token_ids=self._coerce_int_list(getattr(eco, "new_token_ids", None)) if segment_finished else [],
                    output_metadata=output_metadata,
                )
                req_state.streaming.new_prompt_len_snapshot = getattr(
                    eco,
                    "new_prompt_len_snapshot",
                    None,
                )

            # A capture step is delivered on its own, ahead of any ordinary output
            # of the same poll: output kinds that withhold nonfinal outputs
            # (FINAL_ONLY) must not withhold the step's actions.
            if getattr(eco, "action_capture_payload", None) is not None or getattr(
                eco, "action_capture_expected", False
            ):
                await self._route_capture_step(stage_id, eco, req_state, segment_finished)

            if await self._apply_raw_terminal_stage_finish(
                stage_id,
                eco,
                req_state,
            ):
                raw_terminal_request_ids.add(req_state.request_id)

            if (
                await self._report_duplex_session_request_error(
                    stage_id,
                    replica_id,
                    eco,
                    req_state,
                )
                is True
            ):
                reported_session_errors.add(req_state.request_id)
                if request_id is not None:
                    reported_session_errors.add(request_id)
            if isinstance(getattr(eco, "stage_work", None), list):
                self._collect_duplex_stage_work(stage_id, eco, req_state)

        if self._aborting_outputs or (
            self._output_sequence is not None and self._native_registry.sequence() != self._output_sequence
        ):
            raw_outputs.outputs = [
                item
                for item in raw_outputs.outputs
                if not self._superseded(getattr(item, "request_id", None), stage_id)
            ]
        iteration_stats = IterationStats() if self._stat_logger is not None and raw_outputs.outputs else None
        processed = await pool.process_llm_raw_outputs(
            replica_id,
            raw_outputs,
            iteration_stats=iteration_stats,
        )
        if reported_session_errors:
            # Duplex already enqueued the client error. Drop a processor
            # from_error for the same id so it is not delivered again.
            processed = [
                output for output in processed if getattr(output, "request_id", None) not in reported_session_errors
            ]
        self._stamp_poll_segment_finished(stage_id, raw_outputs, processed)

        if self._stat_logger is not None and (raw_outputs.scheduler_stats is not None or iteration_stats is not None):
            self._stat_logger.record(
                raw_outputs.scheduler_stats,
                iteration_stats,
                engine_idx=self._get_replica_engine_idx(stage_id, replica_id),
            )

        _sched_stats = raw_outputs.scheduler_stats
        if (
            self._prom_metrics is not None
            and _sched_stats is not None
            and getattr(_sched_stats, "num_waiting_reqs", None) is not None
        ):
            self._update_stage_replica_waiting(
                stage_id,
                replica_id,
                int(_sched_stats.num_waiting_reqs),
            )

        return processed

    async def _route_upstream_first_audio(self, stage_id: int, replica_id: int, raw_outputs: Any) -> None:
        """Order explicitly marked first audio ahead of a codec that skipped it.

        The sender and codec run independently. Keep overtaking codec outputs,
        including terminal outputs, on the request until its first PCM arrives.
        Cancellation and stage errors use ordinary request cleanup.
        """
        kept = []
        final_output = self.stage_pools[stage_id].final_output
        for eco in raw_outputs.outputs:
            if self._superseded(getattr(eco, "request_id", None), stage_id):
                hashes = getattr(eco, "mm_cache_miss_hashes", None)
                if hashes:
                    if stage_id == 0:
                        await self.output_async_queue.put(MMCacheInvalidationMessage(mm_cache_miss_hashes=hashes))
                    else:
                        await asyncio.to_thread(self._invalidate_stage_mm_cache, stage_id, hashes)
                continue
            mm = getattr(eco, "multimodal_output", None)
            is_first = isinstance(mm, dict) and bool(mm.pop(FIRST_AUDIO_KEY, False))
            requires_first = isinstance(mm, dict) and bool(mm.pop(FIRST_AUDIO_REQUIRED_KEY, False))
            request_id = getattr(eco, "request_id", None)
            req_state = self.request_states.get(request_id) if request_id is not None else None
            if is_first:
                assert isinstance(mm, dict)
                # Only the dedicated first-frame channel is intercepted.
                if (
                    req_state is None
                    or req_state.upstream_first_audio
                    or req_state.pending_upstream_first_audio is not None
                    or (stage_id if final_output else stage_id + 1) > req_state.final_stage_id
                ):
                    continue
                audio = mm.get("model_outputs")
                if not isinstance(audio, torch.Tensor) or audio.numel() == 0:
                    await self._handle_stage_error(stage_id, eco, error="Invalid or empty first-audio payload")
                    continue
                req_state.pending_upstream_first_audio = (stage_id, eco)
                await self._flush_upstream_first_audio(req_state)
                continue
            if (
                req_state is not None
                and final_output
                and not req_state.upstream_first_audio
                and (requires_first or req_state.pending_first_audio_outputs)
                and getattr(eco, "finish_reason", None) != FinishReason.ERROR
            ):
                req_state.pending_first_audio_outputs.append((stage_id, replica_id, eco))
                continue
            kept.append(eco)
        raw_outputs.outputs = kept

    async def _flush_upstream_first_audio(self, req_state: OrchestratorRequestState) -> None:
        """Feed upstream PCM through the codec's normal output-kind contract.

        The source can finish its first frame while downstream prewarm is
        still selecting/registering a replica. Retain that frame until the
        codec owns an output-processor state, then accumulate it before any
        codec output that omitted it. This preserves FINAL_ONLY/CUMULATIVE
        waveforms and downstream consumers such as forced alignment.
        """
        from vllm_omni.engine import OmniEngineCoreOutputs

        pending = req_state.pending_upstream_first_audio
        if pending is None or self.request_states.get(req_state.request_id) is not req_state:
            return
        source_stage, first_output = pending
        codec_stage = source_stage if self.stage_pools[source_stage].final_output else source_stage + 1
        pool = self.stage_pools[codec_stage]
        replica_id = pool.get_bound_replica_id(req_state.request_id)
        if replica_id is None or req_state.request_id not in pool.output_processor.request_states:
            return
        req_state.pending_upstream_first_audio = None
        req_state.upstream_first_audio = True
        try:
            processed = await pool.process_llm_raw_outputs(replica_id, OmniEngineCoreOutputs(outputs=[first_output]))
            await self._handle_processed_outputs(codec_stage, replica_id, processed)
        except EngineDeadError as error:
            await self._handle_dead_replica(codec_stage, replica_id, error)
            return
        except Exception as error:
            # A promised first frame must either enter the codec accumulator
            # or fail its request; leaving it pending would stall completion.
            logger.exception("First-audio output processing failed for %s", req_state.request_id)
            await self._handle_stage_error(codec_stage, first_output, error=str(error))
            return
        if self.request_states.get(req_state.request_id) is not req_state:
            return
        ready, req_state.pending_first_audio_outputs = req_state.pending_first_audio_outputs, []
        for pending_stage, pending_replica, output in ready:
            if self.request_states.get(req_state.request_id) is not req_state:
                break
            terminal: set[str] = set()
            processed = await self._process_llm_stage_outputs(
                pending_stage, pending_replica, OmniEngineCoreOutputs(outputs=[output]), terminal
            )
            await self._handle_processed_outputs(pending_stage, pending_replica, processed)
            await self._finish_raw_terminal_requests(pending_stage, pending_replica, terminal)

    def _absorb_diffusion_metrics(self, stage_id: int, replica_id: int, diffusion_output: Any) -> bool:
        """Drain a diffusion output's piggybacked metrics.

        Returns ``True`` when the output carried nothing but metrics and must
        not be routed. Shared by both orchestration loops: the event-driven
        poller would otherwise hand a metrics-only sentinel to
        ``_handle_processed_outputs`` as if it were a real request output.
        """
        output_metrics = getattr(diffusion_output, "metrics", None)
        if isinstance(output_metrics, dict):
            n_waiting = output_metrics.pop(metric_defs.DIFFUSION_SCHEDULER_WAITING_KEY, None)
            if n_waiting is not None:
                self._update_stage_replica_waiting(stage_id, replica_id, int(n_waiting))
        return diffusion_output.request_id == DIFFUSION_METRICS_ONLY_REQUEST_ID

    async def _dit_load_poll_loop(self) -> None:
        """Periodically collect DiT load and push snapshots to paired AR stages."""
        while not self._shutdown_event.is_set():
            try:
                await self._poll_dit_load_cycle()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("[Orchestrator] DTPS load poll cycle failed", exc_info=True)
            await asyncio.sleep(self._DIT_LOAD_POLL_INTERVAL_S)

    async def _poll_dit_load_cycle(self) -> None:
        """One bounded DTPS pass: collect loads per pair, push one snapshot per pair."""
        state = self._dit_load_state
        if state is None or not self._dit_load_aware:
            return
        for pair in self._dtps_pairs:
            dit_stage_id = pair["dit_stage_id"]
            pool = self.stage_pools[dit_stage_id]
            changed = await self._collect_pair_dit_load(dit_stage_id, pool)
            if not changed and dit_stage_id not in self._dit_load_dirty_pairs:
                continue
            success = await self._push_dit_load_to_ar(state, dit_stage_id)
            if success:
                self._dit_load_dirty_pairs.discard(dit_stage_id)
            else:
                self._dit_load_dirty_pairs.add(dit_stage_id)

    async def _collect_pair_dit_load(self, stage_id: int, pool: StagePool) -> bool:
        """Poll one pair's live DiT replicas; return True when any entry changed."""
        state = self._dit_load_state
        fail_counts = self._dit_load_fail_count
        if state is None or fail_counts is None:
            return False
        changed = False
        for replica_id in pool.available_replica_ids():
            if not pool.check_dit_health(replica_id):
                logger.warning(
                    "[OmniDTPS] DiT health check failed for stage-%s rep-%s; evicting its load entry",
                    stage_id,
                    replica_id,
                )
                self._remove_dit_load_entry(stage_id, replica_id)
                changed = True
                continue
            load = await pool.poll_dit_load(replica_id)
            key = (stage_id, replica_id)
            if load is None:
                fail_counts[key] = fail_counts.get(key, 0) + 1
                if fail_counts[key] >= self._DIT_LOAD_EVICT_THRESHOLD:
                    logger.warning(
                        "[OmniDTPS] DiT load poll returned None %d times for stage-%s rep-%s; evicting its load entry",
                        self._DIT_LOAD_EVICT_THRESHOLD,
                        stage_id,
                        replica_id,
                    )
                    self._remove_dit_load_entry(stage_id, replica_id)
                    fail_counts[key] = 0
                    changed = True
                continue
            fail_counts[key] = 0
            waiting, running, waiting_ids, running_ids = load
            try:
                replica_changed = state.update(
                    stage_id,
                    replica_id,
                    waiting,
                    running,
                    waiting_ids=waiting_ids,
                    running_ids=running_ids,
                )
            except Exception:
                logger.debug(
                    "[Orchestrator] DitLoadState.update failed for stage-%s rep-%s",
                    stage_id,
                    replica_id,
                    exc_info=True,
                )
                continue
            if replica_changed:
                logger.info(
                    "[OmniDTPS] poll stage-%s rep-%s: waiting=%d running=%d",
                    stage_id,
                    replica_id,
                    waiting,
                    running,
                )
                changed = True
        return changed

    def _remove_dit_load_entry(self, stage_id: int, replica_id: int) -> None:
        """Drop one replica's load entry, tolerating state-level failures."""
        state = self._dit_load_state
        if state is None:
            return
        try:
            state.remove(stage_id, replica_id)
        except Exception:
            logger.debug(
                "[Orchestrator] DitLoadState.remove failed for stage-%s rep-%s",
                stage_id,
                replica_id,
                exc_info=True,
            )

    async def _invalidate_dit_load(self, stage_id: int, replica_id: int) -> None:
        """Drop a departed DiT replica's load entry and republish the pair snapshot."""
        if not self._dit_load_aware or self._dit_load_state is None:
            return
        if stage_id not in {p["dit_stage_id"] for p in self._dtps_pairs}:
            return
        self._remove_dit_load_entry(stage_id, replica_id)
        success = await self._push_dit_load_to_ar(self._dit_load_state, stage_id)
        if success:
            self._dit_load_dirty_pairs.discard(stage_id)
        else:
            self._dit_load_dirty_pairs.add(stage_id)

    async def _push_dit_load_to_ar(self, state: DitLoadState, dit_stage_id: int | None = None) -> bool:
        """Push pair snapshots to their AR stages via the UTILITY channel."""
        if not self._dit_load_aware:
            return True
        all_ok = True
        for pair in self._dtps_pairs:
            if dit_stage_id is not None and pair["dit_stage_id"] != dit_stage_id:
                continue
            ar_stage_id = pair["ar_stage_id"]
            snapshot = state.snapshot(stage_id=pair["dit_stage_id"])
            pool = self.stage_pools[ar_stage_id]
            if not await pool.push_dit_load(snapshot):
                all_ok = False
        return all_ok

    async def _orchestration_loop(self) -> None:
        """Poll stage pools and route logical outputs."""
        while not self._shutdown_event.is_set():
            idle = True
            for stage_id in range(self.num_stages):
                pool = self.stage_pools[stage_id]
                for replica_id in pool.available_replica_ids():
                    if self._shutdown_event.is_set():
                        return
                    raw_terminal_request_ids: set[str] = set()

                    # Shared catch so a dead replica on either poll path is
                    # evicted rather than tearing down every stage (#4285).
                    try:
                        if pool.stage_type == "diffusion":
                            diffusion_output = pool.poll_diffusion_output(replica_id)
                            if diffusion_output is None:
                                continue

                            if self._absorb_diffusion_metrics(stage_id, replica_id, diffusion_output):
                                idle = False
                                continue

                            if not is_diffusion_request_started_output(diffusion_output):
                                diffusion_output = await pool.process_diffusion_output(diffusion_output)
                                if diffusion_output is None:
                                    idle = False
                                    continue
                                pool.record_output_timestamps([diffusion_output])
                            processed = [diffusion_output]
                        else:
                            raw_outputs = await pool.poll_llm_raw_output(replica_id, timeout_s=0.001)
                            if raw_outputs is None:
                                continue

                            processed = await self._process_llm_stage_outputs(
                                stage_id, replica_id, raw_outputs, raw_terminal_request_ids
                            )
                    except asyncio.CancelledError:
                        raise
                    except EngineDeadError as e:
                        await self._handle_dead_replica(stage_id, replica_id, e)
                        continue
                    except Exception:
                        if self._shutdown_event.is_set():
                            return
                        logger.exception(
                            "[Orchestrator] Stage-%s replica-%s processing failed",
                            stage_id,
                            replica_id,
                        )
                        raise

                    await self._handle_processed_outputs(stage_id, replica_id, processed)
                    await self._finish_raw_terminal_requests(stage_id, replica_id, raw_terminal_request_ids)
                    idle = False

            self._orch_monitor.note_loop(idle=idle)
            if idle:
                await asyncio.sleep(0.001)
            else:
                await asyncio.sleep(0)

    async def _orchestration_loop_event_driven(self) -> None:
        """Event-driven variant of ``_orchestration_loop``.

        The default loop; ``VLLM_OMNI_EVENT_DRIVEN_ORCH=0`` selects the legacy
        poll loop instead. Stage outputs arrive through ``_output_events``,
        whose replica readers await ``client.get_output_async()`` — the same
        pattern vLLM's own ``AsyncLLM`` output handler uses. This coroutine
        consumes them serially, so routing/handling semantics are identical to
        the legacy loop; only the 1 ms poll cadence (and its per-tick
        ``asyncio.wait_for`` task churn) is removed.
        """
        events: Any = self._output_events()
        reconcile: bool | None = None
        try:
            while True:
                try:
                    event = await events.asend(reconcile)
                except StopAsyncIteration:
                    return
                reconcile = None
                if event is None:
                    self._orch_monitor.note_loop(idle=True)
                    continue
                kind, stage_id, replica_id, payload, dispatch_wait_ms = event

                if kind == "error":
                    # replica_id < 0 means the failure was raised by a poller
                    # task itself rather than attributed to one replica, so
                    # there is nothing to evict -- and evict_replica() rejects
                    # an out-of-range id, which would turn a survivable death
                    # into a ValueError out of the dispatcher.
                    if isinstance(payload, EngineDeadError) and replica_id >= 0:
                        # Same per-replica isolation as the legacy loop (#4285):
                        # evict and keep serving. Reconcile immediately so the
                        # dead replica's reader is reaped now rather than at the
                        # next scheduled tick. Skip a replica already evicted by
                        # an earlier error from the same slot -- evict_replica()
                        # would shut a None client down a second time.
                        if replica_id in self.stage_pools[stage_id].live_replica_ids():
                            await self._handle_dead_replica(stage_id, replica_id, payload)
                        reconcile = True
                        continue
                    if self._shutdown_event.is_set():
                        return
                    logger.error(
                        "[Orchestrator] Stage-%s replica-%s reader failed: %r",
                        stage_id,
                        replica_id,
                        payload,
                    )
                    raise payload

                raw_terminal_request_ids: set[str] = set()
                try:
                    if kind == "diffusion":
                        pool = self.stage_pools[stage_id]
                        if self._absorb_diffusion_metrics(stage_id, replica_id, payload):
                            self._orch_monitor.note_loop(idle=False)
                            continue
                        if not is_diffusion_request_started_output(payload):
                            payload = await pool.process_diffusion_output(payload)
                            if payload is None:
                                self._orch_monitor.note_loop(idle=False)
                                continue
                            pool.record_output_timestamps([payload])
                        processed = [payload]
                    else:
                        processed = await self._process_llm_stage_outputs(
                            stage_id, replica_id, payload, raw_terminal_request_ids
                        )
                except asyncio.CancelledError:
                    raise
                except EngineDeadError as e:
                    if replica_id in self.stage_pools[stage_id].live_replica_ids():
                        await self._handle_dead_replica(stage_id, replica_id, e)
                    reconcile = True
                    continue
                except Exception:
                    if self._shutdown_event.is_set():
                        return
                    logger.exception(
                        "[Orchestrator] Stage-%s replica-%s processing failed",
                        stage_id,
                        replica_id,
                    )
                    raise

                self._record_dispatch_residence(
                    stage_id,
                    processed,
                    dispatch_wait_ms,
                    raw_terminal_request_ids,
                )
                await self._handle_processed_outputs(stage_id, replica_id, processed)
                await self._finish_raw_terminal_requests(stage_id, replica_id, raw_terminal_request_ids)
                # Mirrors the legacy loop, which sets idle=False only after a
                # poll produced outputs that were routed -- an evicted replica
                # `continue`s above without marking the tick active.
                self._orch_monitor.note_loop(idle=False)
        finally:
            await events.aclose()

    async def _output_events(self) -> AsyncIterator[tuple[str, int, int, Any, float] | None]:
        """Stage output source of the Python event-driven loop.

        Schedules the shared source primitives (``_output_open``,
        ``_output_survey``, ``_output_reconcile``, ``_output_wait`` and
        ``_output_close``): one reader task per available LLM stage replica and
        one poller task per diffusion stage feed a single dispatch queue.
        Yields ``(kind, stage_id, replica_id, payload, dispatch_wait_ms)`` per
        dispatched item, with kind ``llm``, ``diffusion`` or ``error``, and
        ``None`` when a wait times out without one. Sending a truthy value
        reconciles the readers before the next wait. The source ends on
        shutdown; closing it cancels and awaits every task it started. The
        native output driver schedules the same primitives from Rust.
        """
        next_reconcile = self._output_open() + _ORCH_READER_RECONCILE_INTERVAL_S
        try:
            self._output_reconcile(*self._plan_output_readers(), announce=True)
            while not self._shutdown_event.is_set():
                now, shutdown, reconcile, event = await self._output_wait(next_reconcile)
                if shutdown:
                    return
                # Reconcile on a wall-clock schedule, not only when the queue
                # goes idle: under continuous traffic `asyncio.wait` returns on
                # every output and a timeout-only reconcile would never fire,
                # so a replica that registers at runtime would never get a
                # reader and its outputs would never drain.
                if reconcile or now >= next_reconcile:
                    next_reconcile = now + _ORCH_READER_RECONCILE_INTERVAL_S
                    self._output_reconcile(*self._plan_output_readers())
                if event is None:
                    if not reconcile and (yield None):
                        self._output_reconcile(*self._plan_output_readers())
                    continue
                if (yield event):
                    self._output_reconcile(*self._plan_output_readers())
        finally:
            await self._output_close()

    _events_queue: asyncio.Queue[tuple[float, str, int, int, Any]] | None = None

    def _output_open(self) -> float:
        """Start the stage output source and return the monotonic time.

        Creates the dispatch queue, the shutdown and membership wake-up waits,
        and installs the membership listener: replica attach, detach and
        eviction wake the next ``_output_wait`` so the scheduler reconciles
        without waiting for its periodic tick. The listener is thread-safe so a
        pool mutated off the orchestrator loop still wakes it.
        """
        loop = asyncio.get_running_loop()
        wake_event = asyncio.Event()

        def _wake_reconcile() -> None:
            loop.call_soon_threadsafe(wake_event.set)

        self._events_queue = asyncio.Queue()
        self._events_readers: dict[tuple[int, int], tuple[asyncio.Task, Any]] = {}
        self._events_pollers: dict[int, asyncio.Task] = {}
        self._events_reaped: list[asyncio.Task] = []
        self._events_get: asyncio.Task | None = None
        self._events_wake_event = wake_event
        self._events_wake = _wake_reconcile
        self._events_shutdown_wait = asyncio.create_task(self._shutdown_event.wait(), name="orch-shutdown-wait")
        self._events_reconcile_wait = asyncio.create_task(wake_event.wait(), name="orch-reconcile-wait")
        for pool in self.stage_pools:
            pool.membership_listener = _wake_reconcile
        return _time.monotonic()

    def _output_survey(
        self,
    ) -> tuple[
        list[tuple[str | None, list[tuple[int, int | None]]]], list[tuple[int, int, int, bool]], list[tuple[int, bool]]
    ]:
        """Snapshot what the reader plan depends on.

        Returns ``(stages, readers, pollers)``: per stage its kind (``None``
        while no replica is live, ``diffusion`` or ``llm``) and, for LLM
        stages, ``(replica_id, client identity or None)`` of each available
        replica; ``(stage_id, replica_id, client identity, done)`` per reader;
        ``(stage_id, done)`` per diffusion poller. A reader holds its client,
        so a client identity stays unique while the reader exists.
        """
        stages: list[tuple[str | None, list[tuple[int, int | None]]]] = []
        for stage_id in range(self.num_stages):
            pool = self.stage_pools[stage_id]
            stage_type = pool.stage_type
            if stage_type is None or stage_type == "diffusion":
                stages.append((stage_type, []))
                continue
            replicas = []
            for replica_id in pool.available_replica_ids():
                client = pool.clients[replica_id]
                replicas.append((replica_id, None if client is None else id(client)))
            stages.append(("llm", replicas))
        readers = [(key[0], key[1], id(client), task.done()) for key, (task, client) in self._events_readers.items()]
        pollers = [(stage_id, task.done()) for stage_id, task in self._events_pollers.items()]
        return stages, readers, pollers

    def _plan_output_readers(
        self,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[int], list[int]]:
        """Python reader plan over ``_output_survey()``, as ``_output_reconcile`` arguments.

        Walks ``available_replica_ids()`` for parity with the legacy loop, so a
        replica evicted by ``_handle_dead_replica`` (or marked unavailable by
        membership) stops being read. Diffusion pollers are planned here rather
        than spawned once at startup: a stage whose first replica registers at
        runtime only gets its poller once it reports a stage type. A reader
        that exited already queued its failure, so it is left alone until the
        dispatcher evicts the replica; a reader of a swapped client is replaced.
        """
        stages, readers, pollers = self._output_survey()
        running = {(stage_id, replica_id): (client, done) for stage_id, replica_id, client, done in readers}
        poller_done = dict(pollers)
        retire: list[tuple[int, int]] = []
        start: list[tuple[int, int]] = []
        start_pollers: list[int] = []
        live: set[tuple[int, int]] = set()
        live_pools: set[int] = set()
        for stage_id, (stage_type, replicas) in enumerate(stages):
            if stage_type is None:
                continue
            if stage_type == "diffusion":
                live_pools.add(stage_id)
                if poller_done.get(stage_id, True):
                    start_pollers.append(stage_id)
                continue
            for replica_id, client in replicas:
                if client is None:
                    continue
                key = (stage_id, replica_id)
                live.add(key)
                existing = running.get(key)
                if existing is None:
                    start.append(key)
                elif not existing[1] and existing[0] != client:
                    retire.append(key)
                    start.append(key)
        retire.extend(key for key in running if key not in live)
        retire_pollers = [stage_id for stage_id in poller_done if stage_id not in live_pools]
        return retire, start, retire_pollers, start_pollers

    def _output_reconcile(
        self,
        retire_readers: list[tuple[int, int]],
        start_readers: list[tuple[int, int]],
        retire_pollers: list[int],
        start_pollers: list[int],
        announce: bool = False,
    ) -> None:
        """Retire, then start, the planned LLM replica readers and diffusion pollers.

        Retired tasks are cancelled now and awaited by ``_output_close``.
        """
        queue = self._events_queue
        assert queue is not None
        for stage_id, replica_id in retire_readers:
            task, _ = self._events_readers.pop((stage_id, replica_id))
            task.cancel()
            self._events_reaped.append(task)
        for stage_id, replica_id in start_readers:
            client = self.stage_pools[stage_id].clients[replica_id]
            self._events_readers[(stage_id, replica_id)] = (
                asyncio.create_task(
                    self._output_llm_reader(queue, stage_id, replica_id, client),
                    name=f"orch-reader-s{stage_id}r{replica_id}",
                ),
                client,
            )
        for stage_id in retire_pollers:
            task = self._events_pollers.pop(stage_id)
            task.cancel()
            self._events_reaped.append(task)
        for stage_id in start_pollers:
            self._events_pollers[stage_id] = asyncio.create_task(
                self._output_diffusion_poller(queue, stage_id),
                name=f"orch-diffusion-poller-s{stage_id}",
            )
        if announce:
            logger.info(
                "[Orchestrator] Event-driven orchestration loop enabled (%s): "
                "%d LLM replica readers, %d diffusion pollers",
                _EVENT_DRIVEN_ORCH_ENV,
                len(self._events_readers),
                len(self._events_pollers),
            )

    def _stamp_delivery(self, payload: Any) -> Any:
        registry = self._native_registry
        return payload if registry is None else (registry.sequence(), payload)

    def _superseded(self, request_id: str | None, stage_id: int | None = None) -> bool:
        """Reject raw and processed outputs from aborting or superseded registrations."""
        if request_id is None:
            return False
        sequence = self._output_sequence
        registry = self._native_registry
        changed = sequence is not None and registry is not None and registry.sequence() != sequence
        aborting = getattr(self, "_aborting_outputs", None)
        if not changed and not aborting:
            return False
        if stage_id is not None:
            parent = self.stage_pools[stage_id].parallel_sample_parent_id(request_id)
            if parent is not None:
                request_id = parent
        if aborting:
            state = self.request_states.get(request_id)
            if state is not None and any(batch.get(request_id) is state for batch in aborting.values()):
                return True
        return bool(registry is not None and sequence is not None and registry.superseded(request_id, sequence))

    async def _output_wait(self, deadline: float) -> tuple[float, bool, bool, tuple[str, int, int, Any, float] | None]:
        """Wait once for a ready item, shutdown or a membership wake-up, until the monotonic ``deadline``.

        Returns ``(now, shutdown, reconcile, event)``. A fired wake-up is
        re-armed; a ready item is dequeued as ``(kind, stage_id, replica_id,
        payload, dispatch_wait_ms)``, otherwise ``event`` is ``None``.
        """
        queue = self._events_queue
        assert queue is not None
        get = self._events_get
        if get is None:
            get = self._events_get = asyncio.create_task(queue.get(), name="orch-dispatch-get")
        shutdown_wait = self._events_shutdown_wait
        reconcile_wait = self._events_reconcile_wait
        done, _ = await asyncio.wait(
            {get, shutdown_wait, reconcile_wait},
            timeout=max(0.0, deadline - _time.monotonic()),
            return_when=asyncio.FIRST_COMPLETED,
        )
        now = _time.monotonic()
        reconcile = reconcile_wait in done
        if reconcile:
            self._events_wake_event.clear()
            self._events_reconcile_wait = asyncio.create_task(
                self._events_wake_event.wait(), name="orch-reconcile-wait"
            )
        event = None
        if get in done:
            self._events_get = None
            enqueued_at, kind, stage_id, replica_id, payload = get.result()
            dispatch_wait_ms = max((_time.perf_counter() - enqueued_at) * 1000.0, 0.0)
            # Record the queue after dequeue so the gauge reflects work
            # still waiting for dispatch rather than producer-side depth.
            self._orch_monitor.set_dispatch_queue_size(queue.qsize())
            registry = self._native_registry
            if registry is not None and kind != "error":
                self._output_sequence, payload = payload
            event = (kind, stage_id, replica_id, payload, dispatch_wait_ms)
        return now, shutdown_wait in done, reconcile, event

    async def _output_close(self) -> None:
        """Detach the membership listener, then cancel and await every source task, retired ones included."""
        if self._events_queue is None:
            return
        self._events_queue = None
        for pool in self.stage_pools:
            if pool.membership_listener is self._events_wake:
                pool.membership_listener = None
        tasks = [
            self._events_shutdown_wait,
            self._events_reconcile_wait,
            *(task for task, _ in self._events_readers.values()),
            *self._events_pollers.values(),
            *self._events_reaped,
        ]
        if self._events_get is not None:
            tasks.append(self._events_get)
        self._events_readers.clear()
        self._events_pollers.clear()
        self._events_reaped.clear()
        self._events_get = None
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _output_llm_reader(
        self, queue: asyncio.Queue[tuple[float, str, int, int, Any]], stage_id: int, replica_id: int, client: Any
    ) -> None:
        """Feed one LLM replica's raw outputs, then its failure, to the dispatch queue."""
        try:
            pool = self.stage_pools[stage_id]
            while not self._shutdown_event.is_set():
                # Read through the pool so this loop shares the legacy
                # poll's keep/drop rule and MR V2 payload rehydration. Only
                # a fully empty batch comes back as None. A poll-style
                # client returns one instead of blocking, so keep the
                # legacy 1 ms cadence for those; a blocking client only
                # lands here rarely, where 1 ms is irrelevant.
                raw_outputs = await pool.read_llm_raw_output(client)
                if raw_outputs is None:
                    await asyncio.sleep(0.001)
                    continue
                await queue.put((_time.perf_counter(), "llm", stage_id, replica_id, self._stamp_delivery(raw_outputs)))
                self._orch_monitor.set_dispatch_queue_size(queue.qsize())
        except asyncio.CancelledError:
            raise
        except BaseException as e:  # noqa: BLE001 - routed to the dispatcher
            await queue.put((_time.perf_counter(), "error", stage_id, replica_id, e))

    async def _output_diffusion_poller(
        self, queue: asyncio.Queue[tuple[float, str, int, int, Any]], stage_id: int
    ) -> None:
        """Feed one diffusion stage's outputs, keeping its nowait-poll contract, to the dispatch queue."""
        pool = self.stage_pools[stage_id]
        try:
            while not self._shutdown_event.is_set():
                got = False
                for replica_id in pool.available_replica_ids():
                    try:
                        output = pool.poll_diffusion_output(replica_id)
                    except EngineDeadError as e:
                        await queue.put((_time.perf_counter(), "error", stage_id, replica_id, e))
                        continue
                    if output is None:
                        continue
                    await queue.put(
                        (_time.perf_counter(), "diffusion", stage_id, replica_id, self._stamp_delivery(output))
                    )
                    self._orch_monitor.set_dispatch_queue_size(queue.qsize())
                    got = True
                await asyncio.sleep(0 if got else 0.001)
        except asyncio.CancelledError:
            raise
        except BaseException as e:  # noqa: BLE001 - routed to the dispatcher
            await queue.put((_time.perf_counter(), "error", stage_id, -1, e))

    async def _route_capture_step(self, stage_id: int, eco: Any, req_state: Any, segment_finished: bool) -> None:
        """Hand one step's action-capture payload to the request's session.

        The base orchestrator has no session to deliver to; the duplex
        orchestrator queues a capture step on the owning session's mailbox.
        """
        del stage_id, eco, req_state, segment_finished

    async def _handle_processed_outputs(self, stage_id: int, replica_id: int, outputs: list[Any]) -> None:
        """Route processed stage outputs produced by one stage poll."""
        for output in outputs:
            if self._superseded(output.request_id):
                continue
            req_state = self.request_states.get(output.request_id)
            if req_state is None:
                logger.warning(
                    "[Orchestrator] Dropping output for unknown req %s at stage-%s (known reqs: %s)",
                    output.request_id,
                    stage_id,
                    list(self.request_states.keys()),
                )
                continue

            if getattr(output, "error", None) is not None:
                await self._handle_stage_error(stage_id, output)
                continue

            stage_metrics = None
            segment_finished = req_state.streaming.enabled and req_state.streaming.segment(stage_id).finished
            if output.finished or segment_finished:
                stage_metrics = self._attach_finished_stage_metrics(stage_id, replica_id, output, req_state)

            await self._route_output(stage_id, replica_id, output, req_state, stage_metrics)
            self._note_routed_stage_output(stage_id, output, req_state)

    def _attach_finished_stage_metrics(
        self,
        stage_id: int,
        replica_id: int,
        output: object,
        req_state: OrchestratorRequestState,
    ) -> StageRequestMetrics:
        """Build finished-stage metrics and fold scheduler wait into queue wait.

        The pool returns the measured wait. This method, which owns the request
        timings, adds it before the per-stage copy. ``extract_queue_wait_s``
        later reads that one key.
        """
        pool = self.stage_pools[stage_id]
        stage_metrics = pool.build_stage_metrics(
            [output],
            submit_ts=req_state.stage_submit_ts.get(stage_id, _time.time()),
            submit_perf=req_state.stage_submit_perf.get(stage_id),
            request_timestamp=req_state.request_timestamp,
            replica_id=replica_id,
            sampling_params=req_state.sampling_params_list[stage_id],
        )
        wait_ms = stage_metrics.scheduler_queue_wait_ms
        if wait_ms is not None:
            # A missing orchestrator hop still records the scheduler wait.
            req_state.pipeline_timings["queue_wait_ms"] = req_state.pipeline_timings.get("queue_wait_ms", 0.0) + wait_ms
        if self.collect_stage_metrics:
            stage_metrics.pipeline_timings = dict(req_state.pipeline_timings)
            stage_metrics.orchestrator_snapshot = self._orch_monitor.snapshot()
        dispatch_batches = req_state.dispatch_batches.pop(stage_id, None)
        if dispatch_batches is not None:
            stage_metrics.orchestrator_dispatch_wait_ms = req_state.dispatch_wait_total_ms.pop(stage_id, 0.0)
            stage_metrics.orchestrator_dispatch_wait_max_ms = req_state.dispatch_wait_max_ms.pop(stage_id, 0.0)
            stage_metrics.orchestrator_dispatch_batches = dispatch_batches
        return stage_metrics

    async def _handle_stage_error(
        self,
        stage_id: int,
        output: Any,
        *,
        error: str | None = None,
        error_type: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Emit a frontend-visible error and clean up request state.

        ``request_id`` overrides ``output.request_id``, e.g. the request of a failed n > 1 sample.
        """
        request_id = request_id or output.request_id
        if self._cfg_tracker.is_companion(request_id):
            parent_id = self._cfg_tracker.get_parent_id(request_id) or request_id
        else:
            parent_id = request_id
        resolved_error_type: str | None
        if getattr(output, "mm_cache_miss_hashes", None):
            resolved_error_type = "ServiceUnavailableError"
        elif error_type is not None:
            resolved_error_type = error_type
        else:
            resolved_error_type = getattr(output, "error_type", None)
        await self.output_async_queue.put(
            ErrorMessage(
                request_id=parent_id,
                stage_id=stage_id,
                error=error if error is not None else output.error,
                status_code=503
                if getattr(output, "mm_cache_miss_hashes", None)
                else getattr(output, "error_status_code", None),
                error_type=resolved_error_type,
                mm_cache_miss_hashes=getattr(output, "mm_cache_miss_hashes", None),
            )
        )
        await self._cleanup_request_ids(
            [parent_id, *self._cfg_tracker.cleanup_parent(parent_id)],
            abort=True,
            release_owners=True,
            trace_error=resolved_error_type or "stage_error",
        )

    def _update_stage_replica_waiting(self, stage_id: int, replica_id: int, n_waiting: int) -> None:
        """Update one replica snapshot and expose the stage-wide total."""
        self._stage_replica_waiting[(stage_id, replica_id)] = max(int(n_waiting), 0)
        self._set_stage_waiting_total(stage_id)
        self._sync_engines_waiting_counter()

    def _remove_stage_replica_waiting(self, stage_id: int, replica_id: int) -> None:
        """Drop a dead replica's snapshot and refresh the stage total."""
        self._stage_replica_waiting.pop((stage_id, replica_id), None)
        self._set_stage_waiting_total(stage_id)
        self._sync_engines_waiting_counter()

    def _remove_stage_replica_metrics(self, stage_id: int, replica_id: int) -> None:
        self._remove_stage_replica_waiting(stage_id, replica_id)
        engine_idx = self._stage_replica_to_engine_idx.get((stage_id, replica_id))
        if self._stat_logger is not None and engine_idx is not None:
            self._stat_logger.remove_stage_post_warmup_memory(engine_idx=engine_idx)

    async def _handle_replica_removed(self, stage_id: int, replica_id: int) -> None:
        """Membership detach: drop stats, then let the stage owner react.

        The owner seam runs before ``MembershipController`` cleans up the requests
        the removed address was routing, so a session-based owner can close its
        sessions with a typed error instead of letting them time out.
        """
        self._remove_stage_replica_metrics(stage_id, replica_id)
        await self._invalidate_dit_load(stage_id, replica_id)
        await self._on_replica_removed(stage_id, replica_id)

    async def _on_replica_removed(
        self, stage_id: int, replica_id: int, *, error: EngineDeadError | None = None
    ) -> None:
        """Notify the stage owner after detach or eviction, before request cleanup."""

    def _sync_engines_waiting_counter(self) -> None:
        """Aggregate per-replica waiting into the counter shared with the
        frontend so engine-queued requests show as waiting, not running."""
        counter = self._engines_waiting_counter
        if counter is not None:
            counter.value = sum(self._stage_replica_waiting.values())

    def _set_stage_waiting_total(self, stage_id: int) -> None:
        if self._prom_metrics is None:
            return
        total = sum(
            n_waiting
            for (snapshot_stage_id, _), n_waiting in self._stage_replica_waiting.items()
            if snapshot_stage_id == stage_id
        )
        self._prom_metrics.set_stage_waiting_requests(stage_id, total)

    async def _handle_dead_replica(
        self,
        stage_id: int,
        replica_id: int,
        error: EngineDeadError,
        *,
        failed_request_id: str | None = None,
        excluded_request_id: str | None = None,
    ) -> None:
        """Evict a dead stage replica and fail the requests stranded on it (#4285).

        A dead replica must not tear down the whole server: evict it and keep the
        orchestrator loop alive so remaining live replicas / stages keep serving.
        If the stage still has a live replica, fail only the requests bound to the
        dead replica; requests bound to a surviving replica (or not yet bound)
        keep running and can be (re)dispatched. If the stage has no live replica
        left, every request routed through it must fail since none can be served.

        The stranded registrations are captured before the first await. A
        request aborted or re-admitted under the same ID while an earlier
        cleanup awaits is skipped, so a replacement that never used the dead
        replica keeps its binding and CFG tracking. ``excluded_request_id``
        may now belong to a different turn than the failed submit.
        """
        if self.weight_sharing is not None:
            self.weight_sharing.fail(f"stage {stage_id}, replica {replica_id}: {error}")
            raise RuntimeError("shared-weight stage failed; terminating the sharing group") from error
        pool = self.stage_pools[stage_id]
        logger.error(
            "[Orchestrator] Stage-%s replica-%s is dead; evicting it and failing its in-flight requests: %s",
            stage_id,
            replica_id,
            error,
        )
        pool.evict_replica(replica_id)
        self._remove_stage_replica_metrics(stage_id, replica_id)
        stage_has_live = bool(pool.live_replica_ids())
        lifecycle = self._native_lifecycle
        candidates = self.request_states.items()
        stranded_ids = (
            (
                req_id
                for req_id, req_state in candidates
                if stage_id in req_state.stage_submit_ts
                and (pool.get_bound_replica_id(req_id) == replica_id or not stage_has_live)
            )
            if lifecycle is None
            else lifecycle.stranded_requests(
                candidates,
                pool,
                stage_id=stage_id,
                replica_id=replica_id,
                stage_has_live=stage_has_live,
            )
        )
        stranded = [
            self._failure_owner(req_id)
            for req_id in stranded_ids
            if req_id != excluded_request_id and req_id != failed_request_id
        ]
        failed_owner = self._failure_owner(failed_request_id) if failed_request_id is not None else None
        await self._on_replica_removed(stage_id, replica_id, error=error)
        await self._invalidate_dit_load(stage_id, replica_id)
        if failed_owner is not None and self._registration_current(*failed_owner):
            await self._fail_request_dead_stage(failed_owner[1].request_id, stage_id)
        for req_state, guard in stranded:
            if not self._registration_current(req_state, guard):
                continue
            await self.output_async_queue.put(
                ErrorMessage(
                    error=str(error),
                    fatal=True,
                    request_id=guard.request_id,
                    stage_id=stage_id,
                )
            )
        # Use the shared cleanup path so the running counter, PD/CFG state, and
        # bindings across every stage pool are released (not just this pool).
        # abort=True stops the failed requests' in-flight work on surviving
        # stages (abort skips dead/evicted bindings), matching the
        # distributed-membership eviction path.
        for req_state, guard in stranded:
            if not self._registration_current(req_state, guard):
                continue
            req_id = guard.request_id
            await self._cleanup_request_ids(
                [req_id, *self._cfg_tracker.cleanup_parent(req_id)],
                abort=True,
                # A session-owned request has an owner that outlives the stage
                # request: without this the runner and its admission slot
                # survive the replica that was serving them, and the client is
                # told nothing -- the request-scoped ErrorMessage has no
                # frontend request_states entry to land in. No-op for
                # turn-based requests, which have no owner.
                release_owners=True,
                trace_error="engine_dead",
            )

    def _failure_owner(self, req_id: str) -> tuple[OrchestratorRequestState | None, SubmissionIdentity]:
        """Attribute failure to the original registration, including an unregistered dispatch."""
        state = self.request_states.get(req_id)
        identity = (
            self._capture_registration(state, req_id) if state is not None else SubmissionIdentity(req_id, None, None)
        )
        return state, identity

    async def _fail_request_dead_stage(self, req_id: str, stage_id: int) -> None:
        """Fail one request whose target stage has no live replica (#4285).

        Used at dispatch sites so a fully dead stage fails just that request
        instead of raising out of the request/orchestration task and tearing
        down the server. The cleanup releases the running counter, PD/CFG state,
        and bindings across every stage pool; it is a no-op for a request that
        was never registered.
        """
        owner = self._failure_owner(req_id)
        logger.error(
            "[Orchestrator] req=%s: stage-%d has no live replica; failing the request",
            req_id,
            stage_id,
        )
        await self.output_async_queue.put(
            ErrorMessage(
                error=f"Stage-{stage_id} has no live replica",
                fatal=True,
                request_id=req_id,
                stage_id=stage_id,
            )
        )
        if not self._registration_current(*owner):
            return
        await self._cleanup_request_ids(
            [req_id, *self._cfg_tracker.cleanup_parent(req_id)],
            abort=True,
            release_owners=True,
            trace_error="engine_dead",
        )

    async def _fail_request_client_error(
        self,
        req_id: str,
        stage_id: int,
        error: str,
        *,
        status_code: int = HTTPStatus.BAD_REQUEST.value,
        error_type: str = DEFAULT_CLIENT_ERROR_TYPE,
        release_owners: bool = False,
    ) -> None:
        """Fail one request with a non-fatal client error (400 by default).

        The non-fatal counterpart of `_fail_request_dead_stage`: emits a
        client-error ErrorMessage (default `fatal=False`) so the engine keeps
        serving, then releases the request's state across every stage pool.
        """
        await self.output_async_queue.put(
            ErrorMessage(
                error=error,
                status_code=status_code,
                error_type=error_type,
                request_id=req_id,
                stage_id=stage_id,
            )
        )
        await self._cleanup_request_ids(
            [req_id, *self._cfg_tracker.cleanup_parent(req_id)],
            abort=True,
            release_owners=release_owners,
            trace_error=error_type or DEFAULT_CLIENT_ERROR_TYPE,
        )

    async def _dispatch_or_fail_request(
        self,
        dispatch: Callable[[], Awaitable[Any]],
        *,
        req_id: str,
        stage_id: int,
        operation: str,
        dispatch_req_id: str | None = None,
        owner: tuple[OrchestratorRequestState, SubmissionIdentity] | None = None,
    ) -> bool:
        """Run a dispatch action, converting stage unavailability into a
        single-request failure.

        ``dispatch`` is a thunk rather than a bare coroutine so that replica
        selection and other argument setup run inside this guard: a synchronous
        StageUnavailableError raised while building the dispatch is caught here,
        not left to propagate out of the caller.

        Replica eviction can interleave with any dispatch, surfacing as
        StageUnavailableError (no live replica / evicted slot) or
        EngineDeadError (replica died mid-submit before the poll loop evicted
        it). Both mean "this request cannot be placed", not "the server is
        broken": fail the request and keep serving (#4285). An OmniClientError
        raised while building or submitting the request (e.g. by an inter-stage
        bridge rejecting a user-supplied field) is failed as that client error
        with its own status code. An OverflowError
        from encoding an out-of-range request value is likewise failed as a
        client error (400) rather than killing the loop. Other unrelated errors
        propagate. Returns False when the request was failed.

        ``req_id`` is the request the failure is attributed to; ``dispatch_req_id``
        is the id actually being dispatched when it differs (e.g. a CFG companion
        submitted under its parent's attribution) and is used to locate the
        replica that died.

        When ``owner`` was superseded during the await, the failure is no
        longer attributed to ``req_id``, but an EngineDeadError still retires
        the client the send reached if that client is still installed.
        """
        if owner is not None and not self._registration_current(*owner):
            return False
        try:
            await dispatch()
            return owner is None or self._registration_current(*owner)
        except (NativeKVHandoffError, StageUnavailableError, EngineDeadError, OmniClientError, OverflowError) as error:
            if owner is not None and not self._registration_current(*owner):
                logger.warning(
                    "[Orchestrator] Ignoring %s failure from superseded request %s on stage-%s: %s",
                    operation,
                    req_id,
                    stage_id,
                    error,
                )
                if isinstance(error, DeadSubmitError):
                    await self._retire_failed_submit(stage_id, error, excluded_request_id=req_id)
                return False
            if self._native_lifecycle is not None:
                await self._fail_dispatch_native(
                    error, req_id=req_id, stage_id=stage_id, operation=operation, dispatch_req_id=dispatch_req_id
                )
                return False
            e = error
        if isinstance(e, NativeKVHandoffError):
            await self._fail_request_client_error(
                req_id,
                stage_id,
                str(e),
                status_code=HTTPStatus.BAD_GATEWAY.value,
                error_type="NativeKVHandoffError",
                release_owners=True,
            )
            return False
        if isinstance(e, StageUnavailableError):
            # No specific replica to evict: the stage already has no live
            # replica or the chosen slot was evicted. Fail just this request.
            logger.error(
                "[Orchestrator] %s dispatch for req=%s hit unavailable stage-%s: %s",
                operation,
                req_id,
                stage_id,
                e,
            )
            await self._fail_request_dead_stage(req_id, stage_id)
            return False
        if isinstance(e, EngineDeadError):
            # A live replica died mid-submit before the poll loop evicted it.
            # Evict it now (and fail every request bound to it) so a burst of
            # new requests stops round-robining onto the dead slot until the
            # poll catches up. Evict before failing this request, since its
            # cleanup may otherwise try to abort the already-dead engine.
            dead_replica, pinned_replica, live_replicas = self._dead_submit_facts(
                e, req_id=req_id, stage_id=stage_id, dispatch_req_id=dispatch_req_id
            )
            if isinstance(e, DeadSubmitError):
                e = e.original
            if pinned_replica is not None:
                # A failed initial submit rolls back the request binding. The
                # session route still identifies every owner of the dead worker.
                await self._handle_dead_replica(stage_id, pinned_replica, e)
                return False
            logger.error(
                "[Orchestrator] %s dispatch for req=%s hit dead stage-%s replica-%s: %s",
                operation,
                req_id,
                stage_id,
                dead_replica,
                e,
            )
            if dead_replica is not None and dead_replica in live_replicas:
                await self._handle_dead_replica(stage_id, dead_replica, e, failed_request_id=req_id)
            else:
                await self._fail_request_dead_stage(req_id, stage_id)
            return False
        if isinstance(e, OmniClientError):
            # A dispatch (including an inter-stage bridge such as a
            # ``custom_process_input_func``) rejected this request's input: a
            # documented 4xx client error. Fail just this request, as the LLM
            # ``process_engine_inputs`` path already does, instead of letting it
            # escape the orchestration loop and take down every request.
            logger.warning(
                "[Orchestrator] %s dispatch for req=%s rejected by stage-%s: %s",
                operation,
                req_id,
                stage_id,
                e,
            )
            req_state = self.request_states.get(req_id)
            await self._fail_request_client_error(
                req_id,
                stage_id,
                str(e),
                status_code=e.status_code,
                error_type=e.error_type,
                release_owners=bool(getattr(req_state, "session_owned", False)),
            )
            return False
        else:
            # Catch overflow errors in the request payload to ensure that msgpack
            # encoding can't kill the engine; instead, we just fail this request.
            # The frontend should generally validate this as well, but this is needed
            # in case we get values like seed > 2**64-1 from sampling params.
            logger.warning(
                "[Orchestrator] %s dispatch for req=%s hit an unserializable value on stage-%s: %s",
                operation,
                req_id,
                stage_id,
                e,
            )
            await self._fail_request_client_error(
                req_id,
                stage_id,
                f"Request contains a value that cannot be serialized: {e}",
            )
            return False

    async def _retire_failed_submit(
        self, stage_id: int, error: DeadSubmitError, *, excluded_request_id: str | None = None
    ) -> None:
        """Evict only the client that failed and protect an already superseded request."""
        if self.stage_pools[stage_id].holds_client(error.replica_id, error.client):
            await self._handle_dead_replica(
                stage_id, error.replica_id, error.original, excluded_request_id=excluded_request_id
            )

    def _dead_submit_facts(
        self,
        error: EngineDeadError,
        *,
        req_id: str,
        stage_id: int,
        dispatch_req_id: str | None,
    ) -> tuple[int | None, int | None, list[int]]:
        """Use the failed send's destination while that client still occupies the slot."""
        pool = self.stage_pools[stage_id]
        live_replicas = pool.live_replica_ids()
        if isinstance(error, DeadSubmitError) and not pool.holds_client(error.replica_id, error.client):
            return None, None, live_replicas
        pinned_replica = None
        req_state = self.request_states.get(req_id)
        if req_state is not None:
            try:
                pinned_replica = self._session_route(stage_id, req_state)
            except StageUnavailableError:
                pass
        if isinstance(error, DeadSubmitError):
            pinned = pinned_replica if pinned_replica == error.replica_id else None
            return error.replica_id, pinned, live_replicas
        return pool.get_bound_replica_id(dispatch_req_id or req_id), pinned_replica, live_replicas

    async def _fail_dispatch_native(
        self,
        error: BaseException,
        *,
        req_id: str,
        stage_id: int,
        operation: str,
        dispatch_req_id: str | None,
    ) -> None:
        """Fail a rejected dispatch as planned by the native lifecycle policy.

        Collects the facts ``_dispatch_or_fail_request`` reads for the raised
        error class, checked in the same order as its ``except`` clauses.
        """
        req_state = self.request_states.get(req_id)
        facts: dict[str, Any] = {}
        if isinstance(error, NativeKVHandoffError):
            kind = "native_kv_handoff"
        elif isinstance(error, StageUnavailableError):
            kind = "stage_unavailable"
        elif isinstance(error, EngineDeadError):
            kind = "engine_dead"
            bound_replica, pinned_replica, live_replicas = self._dead_submit_facts(
                error, req_id=req_id, stage_id=stage_id, dispatch_req_id=dispatch_req_id
            )
            if isinstance(error, DeadSubmitError):
                error = error.original
            facts["bound_replica_id"] = bound_replica
            if pinned_replica is not None:
                facts["pinned_replica_id"] = pinned_replica
            facts["live_replica_ids"] = live_replicas
        elif isinstance(error, OmniClientError):
            kind = "client"
            facts.update(
                status_code=error.status_code,
                error_type=error.error_type,
                session_owned=bool(getattr(req_state, "session_owned", False)),
            )
        else:
            kind = "overflow"
        plan = self._native_lifecycle.plan_dispatch_failure(
            kind, operation=operation, request_id=req_id, stage_id=stage_id, error=str(error), **facts
        )
        if plan.log_level is not None:
            logger.log(plan.log_level, plan.log_message)
        await self._apply_lifecycle_failure(req_id, plan.failure, error)

    async def _apply_lifecycle_failure(self, req_id: str, failure: Any, error: BaseException | None = None) -> None:
        """Execute a native lifecycle failure through the existing failure paths."""
        if failure.kind == "dead_stage":
            await self._fail_request_dead_stage(req_id, failure.stage_id)
        elif failure.kind == "dead_replica":
            dead_error = cast(EngineDeadError, error)
            if failure.attributed:
                await self._handle_dead_replica(
                    failure.stage_id, failure.replica_id, dead_error, failed_request_id=req_id
                )
            else:
                await self._handle_dead_replica(failure.stage_id, failure.replica_id, dead_error)
        else:
            options: dict[str, Any] = {}
            if failure.status_code is not None:
                options["status_code"] = failure.status_code
            if failure.error_type is not None:
                options["error_type"] = failure.error_type
            if failure.release_owners:
                options["release_owners"] = True
            await self._fail_request_client_error(req_id, failure.stage_id, failure.message, **options)

    # ---- Shared helpers ----

    async def _await_native_abort(self, *request_ids: str) -> None:
        """Wait until no native abort cleanup still holds any of ``request_ids``.

        ``_cleanup_request_ids`` latches every id it aborts under the native
        registry until the stage pools return, because the pools commit their
        output-processor state by external request id after the abort RPC.
        Admitting the same id earlier would let that commit drop the new
        registration's processor mappings. Cancelling a waiter leaves
        the latches untouched.
        """
        latches = self._native_abort_latches
        while latches:
            pending = [latch for rid in request_ids for latch in latches.get(rid, ())]
            if not pending:
                return
            await asyncio.wait(pending)

    def _discard_shared_requests(self, request_ids: list[str]) -> None:
        """Drop unsubmitted shared requests and their frontend-owned artifacts."""
        if self._shared_requests is not None:
            for message in self._shared_requests.discard(request_ids):
                if isinstance(message, StageSubmissionMessage):
                    cleanup_request_artifact_dirs(message.request_artifact_dirs or [])

    def _finish_request_state(
        self,
        state: OrchestratorRequestState,
        status: str,
        trace_error: str | None = None,
        replacement: OrchestratorRequestState | None = None,
    ) -> None:
        """Finalize only resources owned by this registration, even if the ID is already reused."""
        if getattr(state, "_resources_released", False):
            return
        state._resources_released = True
        trace = state.trace
        if trace is not None and (replacement is None or replacement.trace is not trace):
            for name, duration in state.pipeline_timings.items():
                trace.span.set_attribute(f"omni.pipeline.{name}", duration)
            if trace_error is not None:
                trace.fail(trace_error)
            trace.end(status)
        dirs: set[str] = getattr(state, "request_artifact_dirs", set())
        if dirs:
            cleanup_request_artifact_dirs(set(dirs).difference(getattr(replacement, "request_artifact_dirs", ())))
        if state.running_counter_registered and self._running_counter is not None:
            self._running_counter.decrement()
            state.running_counter_registered = False

    async def _cleanup_request_ids(
        self,
        request_ids: list[str],
        *,
        abort: bool = False,
        release_owners: bool = False,
        trace_error: str | None = None,
    ) -> list[OutputMessage]:
        """Release pool bindings and logical request state for the given ids.

        CFG-aware: cleaning a parent releases its tracker state and pulls its
        companions into the batch; cleaning a companion whose parent is NOT in
        the batch and whose output never arrived fails that parent (its bundle
        can never complete). Every teardown path (stage error, abort, replica
        loss, membership unregister) funnels through here, so tracker state
        cannot outlive its requests.

        ``release_owners`` asks the subclass to also release any session that
        owns these requests (error paths pass True); the base ignores it.

        With the native request registry, each id joins the batch with its
        registry generation and state. An id whose registration is replaced or
        retired across an await is dropped from the batch: its bindings,
        transfer resources, KV params, tracker, shared slot and the
        replacement state stay untouched. The superseded state releases its
        own trace, artifact directories and running-counter slot once. Unregistered ids keep the legacy
        cleanup while they stay unregistered.

        An abort suppresses ordinary outputs from the captured registrations
        while the pools collect partial tokens. Only the native admission
        queue defers same-ID retries without blocking other requests.

        Returns:
            Final-stage AR abort ``OutputMessage`` list when ``abort=True``;
            otherwise an empty list.
        """
        if not request_ids:
            return []

        self._discard_shared_requests(request_ids)
        registry = getattr(self, "_native_registry", None)
        generations: dict[str, int | None] = {}
        states: dict[str, Any] = {}

        def capture(ids: list[str]) -> None:
            if registry is not None:
                for rid in ids:
                    if rid not in generations:
                        generations[rid] = registry.generation(rid)
                        states[rid] = registry.get(rid)

        def current(ids: list[str]) -> list[str]:
            if registry is None:
                return ids
            return [rid for rid in ids if registry.generation(rid) == generations.get(rid)]

        policy = self._native_graph_cls
        if policy is not None:
            cleanup_ids, orphaned_pairs = policy.plan_cleanup(
                [
                    (rid, self._cfg_tracker.get_parent_id(rid), self._cfg_tracker.is_companion_done(rid))
                    for rid in request_ids
                ]
            )
            batch = set(cleanup_ids)
            orphaned_parents: dict[str, str] = dict(orphaned_pairs)
        else:
            cleanup_ids = list(dict.fromkeys(request_ids))
            batch = set(cleanup_ids)
            orphaned_parents = {}
            for rid in cleanup_ids:
                pid = self._cfg_tracker.get_parent_id(rid)
                if pid is not None and pid not in batch and not self._cfg_tracker.is_companion_done(rid):
                    orphaned_parents.setdefault(pid, rid)
        capture([*cleanup_ids, *orphaned_parents])
        for pid, cid in orphaned_parents.items():
            if not current([pid]):
                continue
            parent_state = self.request_states.get(pid)
            if parent_state is not None and parent_state.trace is not None:
                parent_state.trace.fail("cfg_companion_lost")
            deferred = self._cfg_tracker.pop_pending_parent(pid)
            await self.output_async_queue.put(
                ErrorMessage(
                    request_id=pid,
                    stage_id=deferred["stage_id"] if deferred is not None else None,
                    error=f"CFG companion {cid} was aborted or lost before its outputs arrived",
                )
            )
            batch.add(pid)
            cleanup_ids.append(pid)
        cleanup_ids = current(cleanup_ids)
        if policy is not None:
            cleanup_ids = policy.extend_cleanup_ids(
                cleanup_ids, [self._cfg_tracker.cleanup_parent(rid) for rid in cleanup_ids]
            )
        else:
            for rid in list(cleanup_ids):
                for cid in self._cfg_tracker.cleanup_parent(rid):
                    if cid not in batch:
                        batch.add(cid)
                        cleanup_ids.append(cid)
        capture(cleanup_ids)
        abort_outputs: list[OutputMessage] = []
        if abort:
            ticket = object()
            active = getattr(self, "_aborting_outputs", None)
            if active is None:
                active = self._aborting_outputs = {}
            active[ticket] = {rid: owner for rid in cleanup_ids if (owner := self.request_states.get(rid)) is not None}
            latches = getattr(self, "_native_abort_latches", None)
            latch: asyncio.Future[None] | None = None
            if latches is not None:
                latch = asyncio.get_running_loop().create_future()
                for rid in cleanup_ids:
                    latches.setdefault(rid, []).append(latch)
            try:
                if registry is None:
                    abort_outputs = await self._abort_request_ids(cleanup_ids)
                else:
                    abort_outputs = await self._abort_request_ids(cleanup_ids, generations)
            finally:
                del active[ticket]
                if latches is not None and latch is not None:
                    latch.set_result(None)
                    for rid in cleanup_ids:
                        held = latches.get(rid)
                        if held is not None:
                            held[:] = [other for other in held if other is not latch]
                            if not held:
                                del latches[rid]
        cleanup_ids = current(cleanup_ids)
        self._release_request_bindings(cleanup_ids)
        self._release_stage_transfer_resources(cleanup_ids)
        for request_id in cleanup_ids:
            self._pd_kv_params.pop(request_id, None)
            if registry is None:
                req_state = self.request_states.pop(request_id, None)
            else:
                req_state = registry.retire(request_id, generations[request_id])
            if req_state is not None:
                self._finish_request_state(req_state, "cancelled" if abort else "success", trace_error)
        retired = set(cleanup_ids)
        for request_id, state in states.items():
            if state is not None and request_id not in retired:
                replacement = self.request_states.get(request_id)
                if replacement is not state:
                    self._finish_request_state(state, "cancelled", trace_error, replacement)
        if self._shared_requests is not None:
            self._shared_requests.finish(cleanup_ids, aborted=abort or trace_error is not None)
        return abort_outputs

    def _stamp_poll_segment_finished(
        self, stage_id: int, raw_outputs: OmniEngineCoreOutputs, processed: list[RequestOutput]
    ) -> None:
        """Bind this poll's ``is_segment_finished`` onto processed outputs.

        Duplex intercept must not read a leftover ``streaming.segments[stage].finished``
        from an earlier sentence park. Turn-based requests do not need this.
        """
        del stage_id, raw_outputs, processed

    def _note_routed_stage_output(
        self,
        stage_id: int,
        output: object,
        req_state: OrchestratorRequestState,
    ) -> None:
        """Record that a processed output was routed; no-op outside duplex."""
        del stage_id, output, req_state

    async def _apply_raw_terminal_stage_finish(
        self,
        stage_id: int,
        eco: Any,
        req_state: OrchestratorRequestState,
    ) -> bool:
        """Record a session-level finish marker and report whether it was terminal.

        Streaming segment stops set ``is_segment_finished=True`` and are handled
        via processed outputs. Session termination (e.g. ``finish_requests`` after
        ``resumable=False``) emits a terminal ``finish_reason`` with
        ``is_segment_finished=False``, but vLLM's output processor may remove the
        request state before that EngineCoreOutput is processed.

        Record raw stage completion here. Client completion is
        resolved after this raw batch passes through the output processor, so a
        real processed output wins over the swallowed-terminal fallback.
        """
        if getattr(eco, "finish_reason", None) is None:
            return False
        policy = self._native_graph_cls
        if policy is not None:
            terminal, mark_stage_finished, mark_final_output_finished = policy.plan_raw_terminal_mark(
                req_state,
                stage_id=stage_id,
                has_finish_reason=True,
                segment_finished=bool(getattr(eco, "is_segment_finished", False)),
            )
            if mark_stage_finished:
                req_state.finished_stage_ids.add(stage_id)
            if mark_final_output_finished:
                req_state.finished_final_output_stage_ids.add(stage_id)
            return terminal
        if getattr(eco, "is_segment_finished", False):
            return False

        req_state.finished_stage_ids.add(stage_id)
        final_output_stage_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
        if stage_id not in final_output_stage_ids:
            return True
        req_state.finished_final_output_stage_ids.add(stage_id)
        return True

    def _collect_duplex_stage_work(
        self,
        stage_id: int,
        eco: Any,
        req_state: OrchestratorRequestState,
    ) -> None:
        """Keep a raw output's duplex work spans for the session (RFC #8325); no-op outside duplex."""
        del stage_id, eco, req_state

    def _annotate_next_stage_inputs(
        self,
        src_stage_id: int,
        req_state: OrchestratorRequestState,
        next_inputs: list[Any],
    ) -> None:
        """Stamp forwarded inputs before they are submitted; no-op outside duplex."""
        del src_stage_id, req_state, next_inputs

    async def _report_duplex_session_request_error(
        self,
        stage_id: int,
        replica_id: int | None,
        eco: Any,
        req_state: OrchestratorRequestState,
    ) -> bool:
        """Turn a scheduler-side error finish of a duplex session request into a request error.

        A duplex session request is resumable, so its terminal outputs are
        deliberately not turned into processed outputs
        (``_finish_raw_terminal_requests`` skips duplex sessions), and vLLM's
        output processor may already have dropped the request state by the
        time the raw ``FinishReason.ERROR`` output arrives. Without this the
        session never learns that its request is gone: the next append
        re-creates the request from scratch and the session silently loses
        its context. Deliver the error to the request's consumer instead so
        the serving layer can fail and close the session.
        """
        if not req_state.session_owned:
            return False
        if getattr(eco, "finish_reason", None) != FinishReason.ERROR:
            return False
        if getattr(eco, "is_segment_finished", False):
            return False
        error, error_type = _stage_request_error_text(eco, "duplex session request failed")
        logger.error(
            "[Orchestrator] Duplex session request %s failed at stage-%s replica-%s: %s",
            req_state.request_id,
            stage_id,
            replica_id,
            error,
        )
        await self.output_async_queue.put(
            ErrorMessage(
                error=error,
                error_type=error_type,
                fatal=False,
                request_id=req_state.request_id,
                stage_id=stage_id,
                mm_cache_miss_hashes=getattr(eco, "mm_cache_miss_hashes", None),
            )
        )
        return True

    async def _finish_session_owned_raw_terminal(
        self,
        stage_id: int,
        replica_id: int,
        request_id: str,
        req_state: OrchestratorRequestState,
        pool: StagePool,
    ) -> None:
        """Route a swallowed duplex request-end through intercept; no-op outside duplex."""
        del stage_id, replica_id, request_id, req_state, pool

    async def _finish_raw_terminal_requests(
        self,
        stage_id: int,
        replica_id: int,
        request_ids: set[str],
    ) -> None:
        """Finish requests whose raw terminal had no processed output.

        With the native control backend the Rust ``GraphPolicy`` chooses each
        request's action; the effects below run exactly once either way.
        """
        native = self._native_graph_cls
        pool = self.stage_pools[stage_id]

        for request_id in request_ids:
            if self._superseded(request_id):
                continue
            req_state = self.request_states.get(request_id)
            if req_state is None:
                continue
            if native is not None:
                action = native.raw_terminal_action(
                    req_state,
                    has_pending=req_state.pending_final_output is not None,
                    final_output=bool(pool.final_output),
                )
            elif req_state.session_owned:
                action = "session"
            elif req_state.pending_final_output is not None:
                # A processed terminal output may have arrived before every submitted
                # stage reported completion. Keep that real output instead of replacing
                # it with the empty raw-terminal fallback below.
                submitted_stage_ids = set(req_state.stage_submit_ts)
                if submitted_stage_ids.issubset(req_state.finished_stage_ids):
                    action = "flush_pending"
                else:
                    # A real terminal output is pending; do not replace it with
                    # the swallowed-output fallback before upstream completion.
                    action = "await_pending"
            elif not pool.final_output:
                # Ordinary raw terminals are client completions only when they
                # come from a configured final-output stage. Non-session ERROR
                # terminals are handled earlier by _handle_stage_error; session
                # errors are reported separately and skipped above.
                action = "ignore"
            else:
                final_output_stage_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
                if final_output_stage_ids.issubset(req_state.finished_final_output_stage_ids):
                    action = "emit_empty"
                else:
                    action = "ignore"

            if action == "session":
                await self._finish_session_owned_raw_terminal(stage_id, replica_id, request_id, req_state, pool)
                continue
            if req_state.trace is not None:
                req_state.trace.finish_stage(stage_id)
            if action == "flush_pending":
                pending = req_state.pending_final_output
                assert pending is not None
                req_state.pending_final_output = None
                await self.output_async_queue.put(pending)
                await self._cleanup_request_ids(
                    [
                        request_id,
                        *self._cfg_tracker.cleanup_parent(request_id),
                    ]
                )
                continue
            if action != "emit_empty":
                continue

            final_output_type = getattr(
                pool.stage_client,
                "final_output_type",
                None,
            )
            logger.info(
                "[Orchestrator] req=%s stage-%s raw terminal produced no processed terminal; returning empty %s output",
                request_id,
                stage_id,
                final_output_type or "text",
            )
            terminal_output = _build_terminal_empty_output(
                request_id,
                final_output_type=final_output_type,
                audio_sample_rate=pool._infer_audio_sample_rate(),
            )
            stage_metrics = self._attach_finished_stage_metrics(
                stage_id,
                replica_id,
                terminal_output,
                req_state,
            )
            await self.output_async_queue.put(
                OutputMessage(
                    request_id=request_id,
                    stage_id=stage_id,
                    replica_id=replica_id,
                    engine_outputs=terminal_output,
                    metrics=stage_metrics,
                    finished=True,
                    stage_submit_ts=req_state.stage_submit_ts.get(stage_id),
                )
            )
            await self._cleanup_request_ids(
                [
                    request_id,
                    *self._cfg_tracker.cleanup_parent(request_id),
                ]
            )

    def _maybe_clone_diffusion_params_for_cfg(self, request_id: str, params: Any) -> Any:
        """Attach CFG companion ids to diffusion sampling params when needed."""
        companion_request_ids = self._cfg_tracker.get_companion_request_ids(request_id)
        if not companion_request_ids:
            return params

        import copy

        from vllm_omni.inputs.data import OmniDiffusionSamplingParams

        if not isinstance(params, OmniDiffusionSamplingParams):
            return params

        params = copy.deepcopy(params)
        params.cfg_kv_request_ids = companion_request_ids
        return params

    def _register_running_request(self, req_state: OrchestratorRequestState) -> None:
        if req_state.running_counter_registered or self._running_counter is None:
            return
        self._running_counter.increment()
        req_state.running_counter_registered = True

    def _capture_registration(
        self, state: OrchestratorRequestState, request_id: str | None = None
    ) -> SubmissionIdentity:
        """Capture the registration before issuing a stage, session or queue operation."""
        rid = state.request_id if request_id is None else request_id
        registry = self._native_registry
        states = getattr(self, "request_states", None)
        if registry is not None:
            token = registry.generation(rid)
        else:
            token = states.get(rid) if states is not None else None
        return SubmissionIdentity(rid, token, getattr(state, "fence", None))

    def _registration_current(self, state: OrchestratorRequestState | None, guard: SubmissionIdentity) -> bool:
        """A submit started outside the registry may finish only while the ID stays unregistered."""
        if guard.fence != getattr(state, "fence", None):
            return False
        aborting = getattr(self, "_aborting_outputs", None)
        if aborting and state is not None and any(batch.get(guard.request_id) is state for batch in aborting.values()):
            return False
        states = getattr(self, "request_states", None)
        current = states.get(guard.request_id) if states is not None else None
        if current is None:
            return guard.token is None
        if current is not state:
            return False
        registry = self._native_registry
        return guard.token is current if registry is None else bool(registry.is_current(guard.request_id, guard.token))

    async def _route_output(
        self,
        stage_id: int,
        replica_id: int,
        output: Any,
        req_state: OrchestratorRequestState,
        stage_metrics: Any,
    ) -> None:
        """Route a processed output: send to frontend and/or forward.

        ``_route_policy`` is chosen at construction: the Rust ``GraphPolicy``
        with the native control backend, otherwise ``PythonGraphPolicy``. It
        makes each routing decision and records the stage marks; the effects
        below run exactly once. Effects after an await run only while the
        registration and duplex fence captured on entry are still current.
        """
        policy = self._route_policy
        guard = self._capture_registration(req_state)
        if not self._registration_current(req_state, guard):
            return
        req_id = output.request_id
        finished = output.finished
        submit_ts = req_state.stage_submit_ts.get(stage_id)
        segment_finished = req_state.streaming.enabled and req_state.streaming.segment(stage_id).finished
        if req_state.trace is not None:
            if stage_id not in req_state.trace.first_outputs and self.stage_pools[stage_id].has_non_empty_output(
                output
            ):
                req_state.trace.output(stage_id)
            if finished and not segment_finished:
                req_state.trace.finish_stage(stage_id)
        plan = policy.plan_stage_output(
            req_state,
            stage_id=stage_id,
            finished=bool(finished),
            segment_finished=bool(segment_finished),
            cfg_companion=bool(finished and self._cfg_tracker.is_companion(req_id)),
            final_output=bool(self.stage_pools[stage_id].final_output),
            yield_stage=stage_id == req_state.yield_stage_id,
            has_stage_metrics=stage_metrics is not None,
            async_chunk=bool(self.async_chunk),
            pd_prefill_stage=self._pd_pair[0] if self._pd_pair is not None else None,
        )
        # CFG companion: stash output so parent can bundle [parent, *companions]
        # into source_outputs for the bridge (e.g. thinker2imagegen).
        if plan.cfg_companion_ready:
            self._cfg_tracker.set_companion_output(req_id, output)
            await self._handle_cfg_companion_ready(req_id)
            if self._registration_current(req_state, guard):
                await self._cleanup_request_ids([req_id])
            return

        policy.commit_stage_marks(req_state, plan)
        request_finished = plan.request_finished
        delivery = plan.delivery
        if delivery == "yield":
            req_state.yield_stage_output = output
        elif delivery == "emit" or delivery == "defer_final":
            message = OutputMessage(
                request_id=req_id,
                stage_id=stage_id,
                replica_id=replica_id,
                engine_outputs=output,
                metrics=stage_metrics,
                finished=plan.message_finished,
                stage_submit_ts=submit_ts,
            )
            if delivery == "defer_final":
                req_state.pending_final_output = message
            else:
                await self.output_async_queue.put(message)
        elif delivery == "metrics":
            await self.output_async_queue.put(
                StageMetricsMessage(
                    request_id=req_id,
                    stage_id=stage_id,
                    replica_id=replica_id,
                    metrics=stage_metrics,
                    stage_submit_ts=submit_ts,
                )
            )
        if not self._registration_current(req_state, guard):
            return

        if plan.capture_pd_prefill:
            kv_params = getattr(output, "kv_transfer_params", None)
            if kv_params is not None:
                self._pd_kv_params[req_id] = kv_params if isinstance(kv_params, dict) else dict(kv_params)
            req_state.pd_prefill_multimodal_output = getattr(output, "multimodal_output", None)

        if await self._intercept_stage_output(stage_id, replica_id, output, req_state, stage_metrics, submit_ts):
            return
        if not self._registration_current(req_state, guard):
            return

        forward = policy.forward_decision(
            req_state,
            next_stage=self._resolve_next_stage_id(stage_id),
            num_stages=len(self.stage_pools),
            finished=bool(finished),
            segment_finished=bool(segment_finished),
            async_chunk=bool(self.async_chunk),
            receives_async_chunks=self._stage_receives_async_chunks,
            cfg_companions_pending=lambda: (
                self._cfg_tracker.has_companions(req_id) and not self._cfg_tracker.all_companions_done(req_id)
            ),
        )
        if forward == "defer_cfg":
            self._cfg_tracker.defer_parent(req_id, output, stage_id)
        elif forward == "forward":
            stage_params = req_state.sampling_params_list[stage_id]
            final_only_finished = policy.first_forward_is_final(
                req_state,
                finished=bool(finished),
                final_only=getattr(stage_params, "output_kind", None) == RequestOutputKind.FINAL_ONLY,
            )
            await self._forward_to_next_stage(
                req_id,
                stage_id,
                output,
                req_state,
                src_replica_id=replica_id,
                is_streaming_session=req_state.streaming.enabled,
                is_final_update=final_only_finished,
            )
            if not self._registration_current(req_state, guard):
                return
            if policy.needs_terminal_forward(
                req_state,
                state_live=guard.token is not None,
                finished=bool(finished),
                first_update_final=final_only_finished,
            ):
                # For streaming sessions, send the terminal (resumable=False) update only on a finish
                await self._forward_to_next_stage(
                    req_id,
                    stage_id,
                    output,
                    req_state,
                    src_replica_id=replica_id,
                    is_streaming_session=True,
                    is_final_update=True,
                )
                if not self._registration_current(req_state, guard):
                    return

        pending = req_state.pending_final_output
        flush_pending, cleanup = policy.plan_completion(
            req_state,
            has_pending=pending is not None,
            request_finished=bool(request_finished),
        )
        if flush_pending:
            assert pending is not None
            req_state.pending_final_output = None
            await self.output_async_queue.put(pending)

        if cleanup and self._registration_current(req_state, guard):
            await self._cleanup_request_ids([req_id, *self._cfg_tracker.cleanup_parent(req_id)])

    def _is_auxiliary_stage(self, stage_id: int) -> bool:
        """Return whether ``stage_id`` is an out-of-band auxiliary stage skipped by sequential forwarding."""
        del stage_id
        return False

    def _native_graph_policy(self) -> Any:
        """Return the Rust ``GraphPolicy`` for the current topology, or None for the Python backend.

        Declared ``engine_input_source`` values and ``_is_auxiliary_stage`` flags
        are re-read on every call, so in-place edits to ``stage_metadata`` or to
        the stage config behind the auxiliary hook take effect immediately, as
        they do for the Python backend. The native graph is rebuilt only when
        that topology changes.
        """
        policy_cls = self._native_graph_cls
        if policy_cls is None:
            return None
        stage_metadata = getattr(self, "stage_metadata", None) or ()
        num_stages = len(self.stage_pools)
        topology = (
            tuple(tuple(getattr(meta, "engine_input_source", None) or ()) for meta in stage_metadata),
            tuple(bool(self._is_auxiliary_stage(stage_id)) for stage_id in range(max(len(stage_metadata), num_stages))),
        )
        cached = self._native_graph
        if cached is not None and cached[0] == topology and cached[1] == num_stages:
            return cached[2]
        sources, auxiliary = topology
        policy = policy_cls([[int(src) for src in stage_sources] for stage_sources in sources], auxiliary, num_stages)
        self._native_graph = (topology, num_stages, policy)
        return policy

    def _resolve_next_stage_id(self, src_stage_id: int, target_stage_id: int | None = None) -> int:
        """Resolve the downstream stage for ``src_stage_id``, skipping auxiliary out-of-band stages."""
        if target_stage_id is not None:
            return int(target_stage_id)
        if self._native_graph_cls is not None:
            return self._native_graph_policy().next_stage(src_stage_id)
        stage_metadata = getattr(self, "stage_metadata", None) or ()
        for candidate in range(src_stage_id + 1, len(stage_metadata)):
            if self._is_auxiliary_stage(candidate):
                continue
            sources = getattr(stage_metadata[candidate], "engine_input_source", None)
            if sources and src_stage_id in sources:
                return candidate
        candidate = src_stage_id + 1
        while candidate < len(self.stage_pools) and self._is_auxiliary_stage(candidate):
            candidate += 1
        return candidate

    def _stage_receives_async_chunks(self, stage_id: int) -> bool:
        """Whether a stage's connector supplies its runtime inputs."""
        pool = self.stage_pools[stage_id]
        model_config = getattr(pool.stage_vllm_config, "model_config", None)
        return stage_receives_chunks(model_config)

    def _get_stage_input_processor(self, stage_id: int) -> Any:
        processor = self._stage_input_processors.get(stage_id)
        if processor is None:
            from vllm_omni.engine.stage_init_utils import build_stage0_input_processor

            processor = build_stage0_input_processor(self.stage_pools[stage_id].stage_vllm_config)
            self._stage_input_processors[stage_id] = processor
        return processor

    def _invalidate_stage_mm_cache(self, stage_id: int, mm_hashes: list[str]) -> None:
        # Multimodal preprocessing uses this same lock in a worker thread.
        with self._prompt_processing_lock:
            processor = self._stage_input_processors.get(stage_id)
            cache = processor.renderer.mm_processor_cache if processor is not None else None
            if cache is not None:
                for mm_hash in mm_hashes:
                    cache.invalidate(mm_hash)

    def _upgrade_processed_stage_request(
        self, request: EngineCoreRequest, raw_prompt: dict[str, Any]
    ) -> EngineCoreRequest:
        prompt_embeds = getattr(request, "prompt_embeds", None)
        additional_information = None
        model_intermediate_buffer = None

        if isinstance(raw_prompt, dict):
            raw_buffer = raw_prompt.get("model_intermediate_buffer")
            if isinstance(raw_buffer, dict):
                model_intermediate_buffer = raw_buffer
            if prompt_embeds is None:
                raw_prompt_embeds = raw_prompt.get("prompt_embeds")
                if isinstance(raw_prompt_embeds, torch.Tensor):
                    prompt_embeds = raw_prompt_embeds
            raw_info = raw_prompt.get("additional_information")
            if isinstance(raw_info, dict):
                # Deferred visuals belong to the raw prompt used for stage
                # handoff, not to the current stage's EngineCore wire payload.
                raw_info = dict(raw_info)
                raw_info.pop("deferred_multi_modal_data", None)
            additional_information = serialize_additional_information(
                raw_info,
                log_prefix="Orchestrator stage input",
            )

        if prompt_embeds is None and additional_information is None and model_intermediate_buffer is None:
            return request

        return OmniEngineCoreRequest.from_request(
            request,
            prompt_embeds=prompt_embeds,
            additional_information=additional_information,
            model_intermediate_buffer=model_intermediate_buffer,
        )

    def _process_stage_inputs_in_worker(
        self, stage_id: int, *, validate_input_tokens: Callable[[int], None] | None = None, **kwargs: Any
    ) -> EngineCoreRequest:
        """Process inputs under the shared lock; subclasses may prepare them first.

        Called only from the joined CPU worker. Generic stages use the ordinary
        processor; duplex specializes preparation before backend admission.
        """
        request = self._get_stage_input_processor(stage_id).process_inputs(**kwargs)
        if validate_input_tokens is not None:
            validate_input_tokens(
                length_from_prompt_token_ids_or_embeds(
                    request.prompt_token_ids, getattr(request, "prompt_embeds", None)
                )
            )
        return request

    async def _process_stage_inputs(
        self, stage_id: int, *, validate_input_tokens: Callable[[int], None] | None = None, **kwargs: Any
    ) -> Any:
        """Join serialized CPU input processing on success, rejection or cancellation."""

        def process() -> Any:
            with self._prompt_processing_lock:
                return self._process_stage_inputs_in_worker(
                    stage_id, validate_input_tokens=validate_input_tokens, **kwargs
                )

        worker = asyncio.create_task(asyncio.to_thread(process))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            # The thread may still be waiting for the lock. Join the actual
            # worker before the submission guard invalidates its cache writes.
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not worker.cancelled():
                worker.exception()
            raise

    def _clear_stage_input_cache(self, stage_id: int) -> None:
        with self._prompt_processing_lock:
            processor = self._stage_input_processors.get(stage_id)
            cache = processor.renderer.mm_processor_cache if processor is not None else None
            # Unsent accesses can change LRU eviction order, so drop the whole
            # sender shadow. SHM allocations may still be read by earlier requests.
            if isinstance(cache, LruKeyReplicatedSenderCache):
                cache.clear_cache()

    @asynccontextmanager
    async def _stage_input_submission(self, stage_id: int) -> AsyncIterator[Callable[[], None]]:
        # The sender cache records media during preprocessing, before transport.
        # Keep the next request out until this one has been sent or invalidated.
        # mark_submitting() starts the uncertain-delivery interval; it does not
        # confirm send completion. Keep preprocessing and dispatch ordered so a
        # later cache-only request cannot overtake the request carrying its data.
        lock = self._stage_input_submission_locks.setdefault(stage_id, asyncio.Lock())
        async with lock:
            processor = self._stage_input_processors.get(stage_id)
            cache = processor.renderer.mm_processor_cache if processor is not None else None
            # This guard serializes the stage's only sender. Keep cumulative
            # writer counts, including cache hits/touches, for earlier readers.
            previous_refs = cache._shm_cache.writer_flag.copy() if isinstance(cache, ShmObjectStoreSenderCache) else {}
            submitting = False
            failed = False

            def mark_submitting() -> None:
                nonlocal submitting
                # Transport errors/cancellation can happen after delivery. Once
                # submission starts, only the receiver may retire these refs.
                submitting = True

            def rollback() -> None:
                with self._prompt_processing_lock:
                    if failed:
                        self._clear_stage_input_cache(stage_id)
                    current_processor = self._stage_input_processors.get(stage_id)
                    current = current_processor.renderer.mm_processor_cache if current_processor is not None else None
                    if not submitting and isinstance(current, ShmObjectStoreSenderCache):
                        if cache is not None and current is not cache:
                            return
                        # Private SHM counter/layout contract verified with vLLM
                        # 0.31.0; keep the real sender/receiver tests on upgrades.
                        storage = current._shm_cache
                        refs = storage.writer_flag
                        # Only restore IDs still alive; eviction may have removed
                        # old objects. Earlier readers retain their ownership.
                        for object_id in refs:
                            if object_id in previous_refs:
                                refs[object_id] = previous_refs[object_id]
                                continue
                            # A new unsent allocation has no readers. Mark its
                            # initial write consumed so it is reclaimable AND a
                            # retry's sender/receiver pre-touches stay balanced.
                            # Leaving both counts at zero would make the receiver
                            # skip its first touch of the now-cached object.
                            address, _ = storage.key_index[storage.id_index[object_id]]
                            with storage.ring_buffer.access_buf(address) as (data, _):
                                data[: storage.flag_bytes] = storage.ring_buffer.int2byte(storage.n_readers)
                            refs[object_id] = 1

            try:
                yield mark_submitting
            except BaseException:
                failed = True
                raise
            finally:
                if failed or not submitting:
                    # Finish rollback before releasing the sender to the next
                    # request, while preserving cancellation during cleanup.
                    cleanup = asyncio.create_task(asyncio.to_thread(rollback))
                    cancelled = None
                    while not cleanup.done():
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError as exc:
                            cancelled = exc
                    cleanup.result()
                    if cancelled is not None and not failed:
                        raise cancelled

    def _preselect_stage_mm_cache_replica(self, req_id: str, stage_id: int, prompt: Any) -> int | None:
        """Bind the receiving replica when the prompt's multimodal cache keys must name it: it
        carries media, and the stage has a sender cache and more than one live replica."""
        prompts = prompt if isinstance(prompt, list) else [prompt]
        if not any(isinstance(p, dict) and p.get("multi_modal_data") for p in prompts):
            return None
        pool = self.stage_pools[stage_id]
        model_config = getattr(pool.stage_vllm_config, "model_config", None)
        cache_gb = getattr(getattr(model_config, "multimodal_config", None), "mm_processor_cache_gb", 0)
        if pool.live_num_replicas <= 1 or not cache_gb:
            return None
        replica_id = pool.preselect_replica_id(req_id)
        if replica_id is None:
            # No serviceable replica yet (distributed mode): unscoped keys could let the
            # sender omit media for the replica that ends up receiving the request.
            raise StageUnavailableError(f"stage {stage_id} has no serviceable replica to bind")
        return replica_id

    def _scope_stage_mm_cache_to_replica(self, stage_id: int, prompt: Any, replica_id: int) -> Any:
        """Return the prompt with its multimodal cache keys scoped to ``replica_id``."""
        prompts = prompt if isinstance(prompt, list) else [prompt]
        model_config = getattr(self.stage_pools[stage_id].stage_vllm_config, "model_config", None)
        mm_config = getattr(model_config, "multimodal_config", None)
        scoped = [
            scope_stage_replica_mm_uuids(
                item,
                stage_id=stage_id,
                replica_id=replica_id,
                model_id=str(getattr(model_config, "model", "")),
                mm_hasher_algorithm=getattr(mm_config, "mm_hasher_algorithm", None) or "blake3",
            )
            for item in prompts
        ]
        return scoped if isinstance(prompt, list) else scoped[0]

    async def _build_entry_stage_request(
        self,
        req_id: str,
        stage_id: int,
        prompt: Any,
        req_state: OrchestratorRequestState,
        lora_request: Any = None,
        replica_id: int | None = None,
    ) -> Any:
        """Process a bypassing request's raw prompt with the input processor that also prepares the
        prompts forwarded to this stage, so the stage keeps a single multimodal cache sender."""
        if replica_id is not None:
            prompt = await asyncio.to_thread(self._scope_stage_mm_cache_to_replica, stage_id, prompt, replica_id)
        request = await self._process_stage_inputs(
            stage_id,
            request_id=req_id,
            prompt=prompt,
            params=req_state.sampling_params_list[stage_id],
            supported_tasks=("generate",),
            arrival_time=req_state.request_timestamp,
            lora_request=lora_request,
        )
        request = self._upgrade_processed_stage_request(request, prompt)
        request.external_req_id = req_id
        return apply_omni_final_stage_metadata(request, req_state.final_stage_id)

    def _next_stage_input_is_tokens(self, next_input: Any) -> bool:
        return isinstance(next_input, dict) and "prompt_token_ids" in next_input

    async def _build_next_stage_request(
        self,
        req_id: str,
        next_stage_id: int,
        next_input: dict[str, Any],
        params: SamplingParams | PoolingParams,
        *,
        mm_features: list | None = None,
        resumable: bool = False,
        payload_sender_info: PayloadSenderInfo | None = None,
        replica_id: int | None = None,
        validate_input_tokens: Callable[[int], None] | None = None,
    ) -> EngineCoreRequest:
        next_pool = self.stage_pools[next_stage_id]
        if self._next_stage_input_is_tokens(next_input):
            request = build_engine_core_request_from_tokens(
                request_id=req_id,
                prompt=next_input,
                params=params,
                model_config=next_pool.stage_vllm_config.model_config,
                mm_features=mm_features,
                resumable=resumable,
            )
            request.external_req_id = request.request_id
            request.payload_sender_info = payload_sender_info
            if validate_input_tokens is not None:
                validate_input_tokens(
                    length_from_prompt_token_ids_or_embeds(request.prompt_token_ids, request.prompt_embeds)
                )
            return request

        if replica_id is not None:
            next_input = await asyncio.to_thread(
                self._scope_stage_mm_cache_to_replica, next_stage_id, next_input, replica_id
            )
        # A pooling stage is driven by PoolingParams; vLLM validates them against
        # the stage's supported tasks, so advertise the model's pooling tasks (or
        # the configured task) instead of generate.
        if isinstance(params, PoolingParams):
            model_cfg = next_pool.stage_vllm_config.model_config
            supported_tasks = tuple(getattr(model_cfg, "supported_tasks", ()) or ()) or (params.task,)
        else:
            supported_tasks = ("generate",)
        validation = {} if validate_input_tokens is None else {"validate_input_tokens": validate_input_tokens}
        request = await self._process_stage_inputs(
            next_stage_id,
            request_id=req_id,
            prompt=next_input,
            params=params,
            supported_tasks=supported_tasks,
            arrival_time=_time.time(),
            resumable=resumable,
            **validation,
        )
        request = self._upgrade_processed_stage_request(request, next_input)
        request.external_req_id = req_id
        request.payload_sender_info = payload_sender_info
        return request

    @staticmethod
    def _completion_multimodal_output(output: Any, completion: Any) -> dict[str, Any]:
        mm_output = getattr(output, "multimodal_output", None)
        if isinstance(mm_output, dict):
            return mm_output
        mm_output = getattr(completion, "multimodal_output", None) if completion is not None else None
        return mm_output if isinstance(mm_output, dict) else {}

    @classmethod
    def _coerce_int_list(cls, value: Any) -> list[int]:
        if value is None:
            return []
        if hasattr(value, "detach"):
            try:
                value = value.detach().cpu().reshape(-1).tolist()
            except Exception:
                return []
        if not isinstance(value, (list, tuple)):
            return []
        out: list[int] = []
        for item in value:
            token_id = cls._coerce_int(item)
            if token_id is not None:
                out.append(token_id)
        return out

    @staticmethod
    def _coerce_int(value: Any) -> int | None:
        if hasattr(value, "detach"):
            try:
                value = value.detach().cpu().reshape(-1)
                if value.numel() == 0:
                    return None
                value = value[0].item()
            except Exception:
                return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    async def _handle_cfg_companion_ready(self, req_id: str) -> None:
        """Mark a CFG companion as done; if all companions are done, flush deferred parent."""
        parent_id = self._cfg_tracker.on_companion_completed(req_id)
        if parent_id is None:
            return

        deferred = self._cfg_tracker.pop_pending_parent(parent_id)
        if deferred is None:
            return

        parent_state = self.request_states.get(parent_id)
        if parent_state is None:
            return

        stage_id = deferred["stage_id"]
        if (stage_id + 1) in parent_state.stage_submit_ts:
            return

        await self._forward_to_next_stage(
            parent_id,
            stage_id,
            deferred["engine_outputs"],
            parent_state,
        )

    async def _handle_kv_ready_raw_outputs(
        self,
        stage_id: int,
        raw_outputs: EngineCoreOutputs,
    ) -> None:
        """Forward split requests once stage-0 KV is ready."""
        if self.async_chunk:
            return

        for raw_output in raw_outputs.outputs:
            kv_params = getattr(raw_output, "kv_transfer_params", None)
            if not (isinstance(kv_params, dict) and kv_params.get("kv_ready")):
                continue
            if self.weight_sharing is not None and getattr(raw_output, "finish_reason", None) is None:
                # KV publication alone must not overlap DiT with unfinished AR.
                continue

            req_id = raw_output.request_id
            if self._superseded(req_id, stage_id):
                continue
            req_state = self.request_states.get(req_id)
            if req_state is None:
                continue
            if req_state.yield_stage_id == stage_id:
                # A yielding request returns the next stage input once its stage finishes.
                continue
            if self._cfg_tracker.is_companion(req_id):
                # kv_ready only says the companion's KV hit the connector; its
                # processed output has not been stashed yet. Counting it as
                # done here let the parent pass the all_companions_done gate
                # and dispatch with 0/N companion outputs (degraded CFG).
                # Done-marking now happens solely on the processed-output path
                # in _route_output, after set_companion_output.
                continue
            if stage_id >= req_state.final_stage_id:
                continue
            if (stage_id + 1) in req_state.stage_submit_ts:
                continue

            if self._cfg_tracker.has_companions(req_id) and not self._cfg_tracker.all_companions_done(req_id):
                self._cfg_tracker.defer_parent(req_id, raw_output, stage_id)
            else:
                await self._forward_to_next_stage(req_id, stage_id, raw_output, req_state)

    def _build_pd_decode_params(self, req_id: str, sp: Any) -> Any:
        """Build decode-side sampling params with KV transfer params for PD routing.

        Clones the sampling params and injects kv_transfer_params that tell the
        decode engine where to pull the KV cache from (prefill engine's bootstrap addr).
        """
        sp = sp.clone()
        if sp.extra_args is None:
            sp.extra_args = {}

        # Get KV params captured from the prefill output (must include remote_request_id).
        kv_prefill_params = self._pd_kv_params.pop(req_id, None)
        if not kv_prefill_params or "remote_request_id" not in kv_prefill_params:
            raise RuntimeError(
                f"[Orchestrator][PD] Missing prefill kv_transfer_params.remote_request_id for req={req_id}"
            )

        decode_kv_params: dict[str, Any] = {
            "transfer_id": f"xfer-{req_id}",
        }

        if self._pd_bootstrap_addr:
            decode_kv_params["remote_bootstrap_addr"] = self._pd_bootstrap_addr

        if self._pd_prefill_engine_id:
            decode_kv_params["remote_engine_id"] = self._pd_prefill_engine_id

        # Overlay params from prefill side (includes remote_request_id set by monkey patch).
        decode_kv_params.update(kv_prefill_params)

        # Ensure these flags are set correctly after any overlay.
        decode_kv_params["do_remote_prefill"] = True
        decode_kv_params["do_remote_decode"] = False
        if not decode_kv_params.get("transfer_id"):
            decode_kv_params["transfer_id"] = f"xfer-{req_id}"

        sp.extra_args["kv_transfer_params"] = decode_kv_params

        logger.debug(
            "[Orchestrator][PD] decode kv_transfer_params for req=%s: %s",
            req_id,
            decode_kv_params,
        )
        return sp

    def _emit_tx_edge(
        self,
        *,
        from_stage: int,
        from_replica: int,
        to_stage: int,
        to_pool: StagePool,
        request_id: str,
        tx_ms: float,
    ) -> None:
        """Emit per-edge transfer_tx_s + transfer_size_bytes histograms.

        ``tx_ms`` is the orchestrator-side wall-clock spent in ``next_pool.
        submit_*`` (serialize + queue submit to the receiving worker). Best-
        effort size_bytes left at 0 — orchestrator doesn't have a cheap handle
        on the serialized payload size; a follow-up can plumb that from the
        connector adapter.
        """
        if self._transfer_emitter is None:
            return
        to_replica = to_pool.get_bound_replica_id(request_id)
        if to_replica is None:
            return
        try:
            self._transfer_emitter.observe_size(from_stage, from_replica, to_stage, to_replica, 0)
            self._transfer_emitter.observe_tx_time(from_stage, from_replica, to_stage, to_replica, tx_ms / 1000.0)
        except Exception:
            logger.debug(
                "[Orchestrator] transfer_tx emit failed for edge %d->%d req=%s",
                from_stage,
                to_stage,
                request_id,
                exc_info=True,
            )

    def _diffusion_params_for_samples(self, req_state: OrchestratorRequestState, src_stage_id: int, params: Any) -> Any:
        """Tell the diffusion stage how many per-sample KV caches to receive."""
        params = _without_per_sample_kv_count(params)
        n = getattr(req_state.sampling_params_list[src_stage_id], "n", 1) or 1
        if n <= 1 or not self.stage_pools[src_stage_id].per_sample_kv:
            return params
        params = copy.copy(params)
        params.extra_args = {**(params.extra_args or {}), PER_SAMPLE_KV_COUNT_KEY: n}
        return params

    def _commit_stage_submission(
        self,
        identity: SubmissionIdentity,
        stage_id: int,
        replica_id: int,
        req_state: OrchestratorRequestState,
        pool: Any,
        *,
        already_submitted: bool,
    ) -> bool:
        """Record a completed submit as stage progress and ownership while ``identity`` owns it."""
        if not self._registration_current(req_state, identity):
            logger.debug(
                "[Orchestrator] req=%s: stage-%s submit completed after its owner changed",
                identity.request_id,
                stage_id,
            )
            return False
        stamp_downstream_stage_submit(
            req_state,
            stage_id,
            pool,
            already_submitted=already_submitted,
            after_submit=True,
        )
        self._on_stage_submitted(stage_id, identity.request_id, replica_id, req_state)
        return True

    async def _forward_to_next_stage(
        self,
        req_id: str,
        src_stage_id: int,
        output: Any,
        req_state: OrchestratorRequestState,
        *,
        src_replica_id: int | None = None,
        is_streaming_session: bool = False,
        is_final_update: bool = False,
        target_stage_id: int | None = None,
        submission: SubmissionIdentity | None = None,
    ) -> None:
        """Forward output to the next stage; a dead stage fails only this request.

        ``submission`` is the identity captured by a caller that awaited before
        forwarding; by default the forward captures it on entry.
        """
        next_logical = self._resolve_next_stage_id(src_stage_id, target_stage_id)
        identity = submission if submission is not None else self._capture_registration(req_state, req_id)
        guard = self._shared_requests.submission(req_id) if self._shared_requests is not None else nullcontext(True)
        async with guard as allowed:
            if not allowed:
                return
            await self._dispatch_or_fail_request(
                lambda: self._forward_to_next_stage_unguarded(
                    req_id,
                    src_stage_id,
                    output,
                    req_state,
                    src_replica_id=src_replica_id,
                    is_streaming_session=is_streaming_session,
                    is_final_update=is_final_update,
                    target_stage_id=next_logical,
                    submission=identity,
                ),
                stage_id=next_logical,
                req_id=identity.request_id,
                owner=(req_state, identity),
                operation="inter-stage forward",
            )

    async def _forward_to_next_stage_unguarded(
        self,
        req_id: str,
        src_stage_id: int,
        output: Any,
        req_state: OrchestratorRequestState,
        *,
        src_replica_id: int | None = None,
        is_streaming_session: bool = False,
        is_final_update: bool = False,
        target_stage_id: int | None = None,
        submission: SubmissionIdentity | None = None,
    ) -> None:
        """Forward output from the current logical stage to the next data-plane stage.

        Each submit commits stage ownership and progress only while
        ``submission`` (captured on entry by default) still owns the request.
        """
        identity = submission if submission is not None else self._capture_registration(req_state, req_id)
        next_logical = self._resolve_next_stage_id(src_stage_id, target_stage_id)
        next_pool = self.stage_pools[next_logical]
        pinned_replica_id = self._session_route(next_logical, req_state)
        if pinned_replica_id is not None:
            next_pool.bind_request_to_replica(req_id, pinned_replica_id)
        route_kwargs: dict[str, Any] = {} if pinned_replica_id is None else {"pinned_replica_id": pinned_replica_id}
        # Fail the request if the next stage has no live replica to forward to (i.e., they died
        # while it was in flight), unless it yields here instead, as /v1/run calls do.
        if req_state.yield_stage_id != src_stage_id and not next_pool.live_replica_ids():
            await self._fail_request_dead_stage(req_id, next_logical)
            return
        next_metadata = self.stage_metadata[next_logical]
        params = req_state.sampling_params_list[next_logical]
        source_outputs = [output]
        next_stage_resumable = is_streaming_session and not is_final_update
        already_submitted = next_logical in req_state.stage_submit_ts
        requires_multimodal_data = next_metadata.requires_multimodal_data
        _t_submit_start = _time.perf_counter()

        if next_metadata.stage_type == "diffusion":
            # Gate: never dispatch with an incomplete CFG bundle. Checked
            # non-destructively BEFORE popping — a pop-then-redefer would lose
            # the partial outputs. all_companions_done is trustworthy here
            # because done-marking happens only after set_companion_output.
            if self._cfg_tracker.has_companions(req_id) and not self._cfg_tracker.all_companions_done(req_id):
                self._cfg_tracker.defer_parent(req_id, output, src_stage_id)
                logger.info(
                    "[Orchestrator] req=%s: CFG companion outputs not all stashed yet; re-deferring parent",
                    req_id,
                )
                return
            # Peek, don't pop: outputs stay stashed until cleanup_parent so a
            # streaming re-submission bundles the complete set again rather
            # than an empty one.
            companion_outputs = self._cfg_tracker.get_companion_outputs(req_id)
            expected = len(self._cfg_tracker.get_companion_request_ids(req_id))
            if expected > len(companion_outputs):
                # Companions are done but outputs are missing — inconsistent
                # tracker state (should be unreachable with peek semantics).
                # Fail the request rather than degrade CFG conditioning.
                logger.error(
                    "[Orchestrator] req=%s: only %d/%d CFG companion outputs available; "
                    "failing the request instead of dispatching degraded CFG",
                    req_id,
                    len(companion_outputs),
                    expected,
                )
                await self.output_async_queue.put(
                    ErrorMessage(
                        request_id=req_id,
                        stage_id=src_stage_id,
                        error=(
                            f"CFG companion outputs incomplete ({len(companion_outputs)}/{expected}); "
                            "request aborted to avoid degraded CFG conditioning"
                        ),
                    )
                )
                if not self._registration_current(req_state, identity):
                    return
                await self._cleanup_request_ids(
                    [req_id, *self._cfg_tracker.cleanup_parent(req_id)],
                    abort=True,
                    trace_error="cfg_companion_missing",
                )
                return
            diffusion_source_outputs = [output, *companion_outputs]
            if next_metadata.custom_process_input_func is not None:
                _t_ar2d = _time.perf_counter()
                _fn = next_metadata.custom_process_input_func
                _extra_kwargs: dict[str, Any] = {}
                # TODO: replace signature probe with explicit kwarg contract.
                try:
                    import inspect as _inspect

                    if "sampling_params" in _inspect.signature(_fn).parameters:
                        _extra_kwargs["sampling_params"] = params
                except (TypeError, ValueError):
                    pass
                diffusion_prompt = _fn(
                    diffusion_source_outputs,
                    req_state.prompt,
                    requires_multimodal_data,
                    **_extra_kwargs,
                )
                _dt_ar2d = (_time.perf_counter() - _t_ar2d) * 1000
                req_state.pipeline_timings["ar2diffusion_ms"] = _dt_ar2d
                logger.info(
                    "[Orchestrator] ar2diffusion req=%s wall_time=%.3fms stage=%d->%d",
                    req_id,
                    _dt_ar2d,
                    src_stage_id,
                    next_logical,
                )
                if diffusion_prompt is None or (isinstance(diffusion_prompt, list) and not diffusion_prompt):
                    error_output = OmniRequestOutput.from_error(
                        req_id,
                        f"Stage-{src_stage_id} produced no valid inputs for diffusion stage-{next_logical}",
                    )
                    logger.warning(
                        "[Orchestrator] req=%s stage=%d produced empty diffusion inputs for stage=%d; "
                        "routing terminal error output",
                        req_id,
                        src_stage_id,
                        next_logical,
                    )
                    await self.output_async_queue.put(
                        OutputMessage(
                            request_id=req_id,
                            stage_id=next_logical,
                            engine_outputs=error_output,
                            metrics=None,
                            finished=True,
                        )
                    )
                    if not self._registration_current(req_state, identity):
                        return
                    await self._cleanup_request_ids(
                        [req_id, *self._cfg_tracker.cleanup_parent(req_id)],
                        trace_error="empty_stage_input",
                    )
                    return
                if isinstance(diffusion_prompt, list) and len(diffusion_prompt) == 1:
                    diffusion_prompt = diffusion_prompt[0]
            else:
                diffusion_prompt = req_state.prompt

            submit_kwargs = self._diffusion_submit_kwargs(req_id, src_stage_id, next_metadata, req_state, output)
            payload_sender_info = self._build_payload_sender_info(src_stage_id, request_id=req_id, req_state=req_state)
            if payload_sender_info is not None:
                submit_kwargs["payload_sender_info"] = payload_sender_info
            await self._submit_to_stage(
                req_id,
                req_state,
                [diffusion_prompt],
                source_stage_id=src_stage_id,
                source_replica_id=src_replica_id,
                receiver_stage_id=next_logical,
                already_submitted=already_submitted,
                t_submit_start=_t_submit_start,
                submit_kwargs=submit_kwargs,
                params_override=cast(Orchestrator, self)._diffusion_params_for_samples(
                    req_state, src_stage_id, self._maybe_clone_diffusion_params_for_cfg(req_id, params)
                ),
                pinned_replica_id=pinned_replica_id,
                submission=identity,
            )
            return

        # PD disaggregation: prefill → decode routing uses original prompt + KV transfer params
        if self._pd_pair is not None and (src_stage_id, next_logical) == self._pd_pair:
            params = self._build_pd_decode_params(req_id, params)

            # Use the original user prompt for the decode stage (not processed embeddings)
            original_prompt = req_state.prompt
            raw_decode_inputs = [original_prompt] if not isinstance(original_prompt, list) else original_prompt

            decode_inputs: list[dict[str, Any]] = []
            for decode_input in raw_decode_inputs:
                if isinstance(decode_input, dict):
                    decode_inputs.append(decode_input)
                    continue
                prompt_token_ids = getattr(decode_input, "prompt_token_ids", None)
                if prompt_token_ids is None:
                    raise TypeError(
                        "[Orchestrator][PD] decode input must be dict or have prompt_token_ids, "
                        f"got {type(decode_input).__name__} for req={req_id}"
                    )
                decode_inputs.append({"prompt_token_ids": list(prompt_token_ids)})

            decode_requests: list[EngineCoreRequest] = []
            for decode_input in decode_inputs:
                request = build_engine_core_request_from_tokens(
                    request_id=req_id,
                    prompt=decode_input,
                    params=params,
                    model_config=next_pool.stage_vllm_config.model_config,
                    mm_features=req_state.mm_features,
                    resumable=next_stage_resumable,
                )
                request.external_req_id = request.request_id
                decode_requests.append(request)

            await self._submit_to_stage(
                req_id,
                req_state,
                decode_requests,
                source_stage_id=src_stage_id,
                source_replica_id=src_replica_id,
                receiver_stage_id=next_logical,
                already_submitted=already_submitted,
                t_submit_start=_t_submit_start,
                pinned_replica_id=pinned_replica_id,
                submission=identity,
            )
            return

        if req_state.pd_prefill_multimodal_output is not None:
            req_state.streaming.bridge_states.setdefault(
                "pd_prefill_multimodal_output_by_req",
                {},
            )[req_id] = req_state.pd_prefill_multimodal_output

        previous_decoder = req_state.streaming.source_token_decoder
        source_processor = self.stage_pools[src_stage_id].output_processor
        tokenizer = getattr(source_processor, "tokenizer", None)
        decode = getattr(tokenizer, "decode", None)
        if callable(decode):
            req_state.streaming.source_token_decoder = decode

        try:
            next_inputs = StageEngineCoreClientBase.process_engine_inputs(
                next_metadata,
                next_pool.stage_vllm_config,
                source_outputs,
                req_state.prompt,
                streaming_context=req_state.streaming,
            )
        except OmniClientError as exc:
            await self._fail_request_client_error(
                req_id,
                next_logical,
                str(exc),
                status_code=exc.status_code,
                error_type=exc.error_type,
                release_owners=req_state.session_owned,
            )
            return
        except Exception as exc:
            logger.exception(
                "[Orchestrator] req=%s process_engine_inputs FAILED for stage-%s",
                req_id,
                next_logical,
            )
            if not await self._handle_forward_failure(req_id, next_logical, req_state, exc):
                raise
            return
        finally:
            req_state.streaming.source_token_decoder = previous_decoder

        if not next_inputs:
            if not getattr(output, "finished", False):
                logger.debug(
                    "[Orchestrator] req=%s stage-%s produced no inputs for stage-%s; waiting for more outputs",
                    req_id,
                    src_stage_id,
                    next_logical,
                )
                return

            final_stage_id = req_state.final_stage_id
            # async-chunk may have prewarmed stages past this one; they will
            # never receive input, so abort them instead of waiting for timeout.
            prewarmed_downstream = any(stage > src_stage_id for stage in req_state.stage_submit_ts)
            final_pool = self.stage_pools[final_stage_id]
            final_output_type = self.stage_metadata[final_stage_id].final_output_type
            terminal_output = _build_terminal_empty_output(
                req_id,
                final_output_type=final_output_type,
                audio_sample_rate=final_pool._infer_audio_sample_rate(),
            )
            submit_ts = stamp_stage_submit(req_state, final_stage_id, refresh=True)
            logger.info(
                "[Orchestrator] req=%s stage-%s produced no terminal inputs for stage-%s; "
                "returning empty %s output from final stage-%s",
                req_id,
                src_stage_id,
                next_logical,
                final_output_type or "text",
                final_stage_id,
            )
            await self.output_async_queue.put(
                OutputMessage(
                    request_id=req_id,
                    stage_id=final_stage_id,
                    replica_id=0,
                    engine_outputs=terminal_output,
                    metrics=None,
                    finished=True,
                    stage_submit_ts=submit_ts,
                )
            )
            if not self._registration_current(req_state, identity):
                return
            await self._cleanup_request_ids(
                [req_id, *self._cfg_tracker.cleanup_parent(req_id)], abort=prewarmed_downstream
            )
            return

        self._annotate_next_stage_inputs(src_stage_id, req_state, next_inputs)
        # Build and submit requests for each input
        yielding = req_state.yield_stage_id == src_stage_id
        yielded_requests: list[EngineCoreRequest] = []
        for next_input in next_inputs:
            # Only AR thinker stages consume encoder mm_features; downstream
            # (talker/code2wav/…) must not see them (avoids encoder-cache misses).
            model_stage = getattr(getattr(next_pool.stage_vllm_config, "model_config", None), "model_stage", None)
            mm_features = req_state.mm_features if model_stage == "thinker" else None
            input_guard = (
                nullcontext()
                if self._next_stage_input_is_tokens(next_input)
                else self._stage_input_submission(next_logical)
            )
            async with input_guard as mark_submitting:
                try:
                    # A yielded request's receiver replica is picked by the call that submits it.
                    scoped_replica_id = (
                        None
                        if yielding or self._next_stage_input_is_tokens(next_input)
                        else self._preselect_stage_mm_cache_replica(req_id, next_logical, next_input)
                    )
                    request = await self._build_next_stage_request(
                        req_id,
                        next_logical,
                        next_input,
                        params=params,
                        mm_features=mm_features,
                        resumable=next_stage_resumable,
                        payload_sender_info=self._build_payload_sender_info(
                            src_stage_id, request_id=req_id, req_state=req_state
                        ),
                        replica_id=scoped_replica_id,
                    )
                except (ValueError, VLLMClientError) as exc:
                    if not self._next_stage_input_is_tokens(next_input):
                        # Rendering may have cached media before validation or
                        # request conversion failed, without returning mm_features.
                        await asyncio.to_thread(self._clear_stage_input_cache, next_logical)
                    if not self._registration_current(req_state, identity):
                        return
                    # A forwarded input rejected by this stage fails only its request.
                    logger.warning(
                        "[Orchestrator] req=%s: stage-%s rejected the forwarded input: %s", req_id, next_logical, exc
                    )
                    await self._fail_request_client_error(
                        req_id, next_logical, str(exc), release_owners=req_state.session_owned
                    )
                    return
                request_is_current = self._registration_current(req_state, identity)
                if yielding or not request_is_current:
                    # Not sent from here, so the sender cache must not count its media as delivered.
                    if not self._next_stage_input_is_tokens(next_input):
                        await asyncio.to_thread(self._clear_stage_input_cache, next_logical)
                    if not request_is_current or not self._registration_current(req_state, identity):
                        return
                    yielded_requests.append(request)
                    continue

                if mark_submitting is not None:
                    mark_submitting()
                stamp_downstream_stage_submit(
                    req_state,
                    next_logical,
                    next_pool,
                    already_submitted=already_submitted,
                    after_submit=False,
                )
                if already_submitted:
                    replica_id = await next_pool.submit_update(req_id, req_state, request, **route_kwargs)
                else:
                    replica_id = await next_pool.submit_initial(
                        req_id,
                        req_state,
                        request,
                        prompt_text=None,
                        expected_replica_id=scoped_replica_id,
                        **route_kwargs,
                    )
            if not self._commit_stage_submission(
                identity,
                next_logical,
                replica_id,
                req_state,
                next_pool,
                already_submitted=already_submitted,
            ):
                return

        if yielding:
            await self._return_next_stage_input_to_caller(
                req_id,
                req_state,
                yielded_requests,
                source_stage_id=src_stage_id,
                receiver_stage_id=next_logical,
                submit_kwargs=None,
                params_override=None,
            )
            return

        _tx_ms = (_time.perf_counter() - _t_submit_start) * 1000.0
        self._emit_tx_edge(
            from_stage=src_stage_id,
            from_replica=src_replica_id if src_replica_id is not None else 0,
            to_stage=next_logical,
            to_pool=next_pool,
            request_id=req_id,
            tx_ms=_tx_ms,
        )

    async def _submit_to_stage(
        self,
        req_id: str,
        req_state: OrchestratorRequestState,
        requests: list[EngineCoreRequest] | list[OmniPromptType],
        *,
        source_stage_id: int,
        source_replica_id: int | None,
        receiver_stage_id: int,
        already_submitted: bool,
        t_submit_start: float,
        submit_kwargs: DiffusionSubmitKwargs | None = None,
        params_override: OmniSamplingParams | None = None,
        pinned_replica_id: int | None = None,
        requested_replica_id: int | None = None,
        submission: SubmissionIdentity | None = None,
    ) -> None:
        """Submit requests built from the source stage's output to the receiver stage.

        Each submit commits only while ``submission`` (captured on entry by
        default) still owns the request; a stale result stops the remaining submits.
        """
        identity = submission if submission is not None else self._capture_registration(req_state, req_id)
        if req_state.yield_stage_id == source_stage_id:
            await self._return_next_stage_input_to_caller(
                req_id,
                req_state,
                requests,
                source_stage_id=source_stage_id,
                receiver_stage_id=receiver_stage_id,
                submit_kwargs=submit_kwargs,
                params_override=params_override,
            )
            return
        to_pool = self.stage_pools[receiver_stage_id]
        update_kwargs: dict[str, Any] = {"pinned_replica_id": pinned_replica_id}
        if requested_replica_id is not None:
            update_kwargs["requested_replica_id"] = requested_replica_id
        if submit_kwargs is not None:
            update_kwargs["submit_kwargs"] = submit_kwargs
        initial_kwargs = dict(update_kwargs)
        if params_override is not None:
            initial_kwargs["params_override"] = params_override
        for request in requests:
            if not self._registration_current(req_state, identity):
                return
            stamp_downstream_stage_submit(
                req_state,
                receiver_stage_id,
                to_pool,
                already_submitted=already_submitted,
                after_submit=False,
            )
            if already_submitted:
                replica_id = await to_pool.submit_update(req_id, req_state, request, **update_kwargs)
            else:
                replica_id = await to_pool.submit_initial(req_id, req_state, request, **initial_kwargs)
            if not self._commit_stage_submission(
                identity,
                receiver_stage_id,
                replica_id,
                req_state,
                to_pool,
                already_submitted=already_submitted,
            ):
                return

        self._emit_tx_edge(
            from_stage=source_stage_id,
            from_replica=source_replica_id if source_replica_id is not None else 0,
            to_stage=receiver_stage_id,
            to_pool=to_pool,
            request_id=req_id,
            tx_ms=(_time.perf_counter() - t_submit_start) * 1000.0,
        )

    async def _return_next_stage_input_to_caller(
        self,
        req_id: str,
        req_state: OrchestratorRequestState,
        requests: list[EngineCoreRequest] | list[OmniPromptType],
        *,
        source_stage_id: int,
        receiver_stage_id: int,
        submit_kwargs: DiffusionSubmitKwargs | None,
        params_override: OmniSamplingParams | None,
    ) -> None:
        """End a request at its yielded stage and return the next stage's input to the caller."""
        sampling_params_list = list(req_state.sampling_params_list)
        if params_override is not None:
            # Param overrides are needed in cases like diffusion, where request-specific values like CFG companion
            # ids have been folded into the params. This is important since run requests are stateless between stages
            sampling_params_list[receiver_stage_id] = params_override
        await self._cleanup_request_ids([req_id])
        await self.output_async_queue.put(
            NextStageInputMessage(
                request_id=req_id,
                source_stage_id=source_stage_id,
                receiver_stage_id=receiver_stage_id,
                requests=requests,
                submit_kwargs=submit_kwargs,
                stage_output=req_state.yield_stage_output,
                prompt=req_state.prompt,
                sampling_params_list=sampling_params_list,
            )
        )

    def _prewarm_downstream_resumable(
        self, stage_id: int, entry_request: Any, req_state: OrchestratorRequestState
    ) -> bool:
        """Keep the entry request's streaming lifetime on downstream stages."""
        del stage_id
        return bool(getattr(entry_request, "resumable", req_state.streaming.enabled))

    async def _prewarm_async_chunk_stages(
        self,
        request_id: str,
        entry_request: Any,
        req_state: OrchestratorRequestState,
        *,
        attach_prewarm_payload: bool = False,
        submission: SubmissionIdentity | None = None,
    ) -> bool:
        """Pre-submit the stages after the request's entry stage for async-chunk mode.

        ``attach_prewarm_payload`` adds each LLM stage's
        ``async_chunk_prewarm_payload_func`` output to its placeholder. Only the
        initial add sets it; a re-prewarm would resend the payload for a
        request the stage already holds.

        Returns False when the request was failed and cleaned up in here, or
        when ``submission`` (captured on entry by default) stopped owning it
        across a submit, so a caller still holding ``req_state`` stops instead
        of recording state for a registration or turn that replaced it.
        """
        identity = submission if submission is not None else self._capture_registration(req_state, request_id)
        entry_stage_id = req_state.entry_stage_id
        if req_state.final_stage_id <= entry_stage_id:
            return True
        if not self._registration_current(req_state, identity):
            return False

        prompt_token_ids = getattr(entry_request, "prompt_token_ids", None)
        if prompt_token_ids is None:
            # R1.3 of #4855. Skipping the prewarm leaves every downstream stage
            # unsubmitted, so the request produces no output and no error -- it
            # just stops. An embeds-only prompt in async-chunk mode is a config
            # mistake, and the client should hear about it now rather than wait
            # for the stage-input deadline to notice nothing ever arrived.
            #
            # Non-fatal, with a 4xx: `fatal=True` means "the engine is dead", and
            # the entrypoints act on it -- `OmniBase._handle_output_message`
            # raises `OmniEngineDeadError` out of `OmniLLM.generate`'s batch loop,
            # failing every other request in that batch, and the serving layer
            # calls `terminate_if_errored`. One client's bad prompt must not do
            # either. This is the same shape `_handle_stage_error` uses for a
            # request-scoped client error.
            logger.error(
                "[Orchestrator] req=%s: async_chunk prewarm needs entry-stage prompt_token_ids "
                "and none were provided; failing the request",
                request_id,
            )
            await self._fail_request_client_error(
                request_id,
                entry_stage_id,
                "async_chunk requires prompt_token_ids on the entry-stage request; "
                "an embeds-only prompt cannot prewarm downstream stages",
                release_owners=True,
            )
            return False

        policy = self._native_graph_policy()
        prewarm_stage_ids = (
            policy.prewarm_stages(entry_stage_id, req_state.final_stage_id)
            if policy is not None
            else range(entry_stage_id + 1, req_state.final_stage_id + 1)
        )
        for next_stage_id in prewarm_stage_ids:
            if not self._registration_current(req_state, identity):
                return False
            if policy is None and self._is_auxiliary_stage(next_stage_id):
                continue
            next_pool = self.stage_pools[next_stage_id]
            params = req_state.sampling_params_list[next_stage_id]
            if not self._stage_receives_async_chunks(next_stage_id):
                # Outgoing-only stages receive their first real input from the
                # orchestrator. Pre-submitting a placeholder lets it race and
                # execute before that conditioning payload arrives.
                continue

            if policy is not None:
                prev_stage_id = policy.upstream_source(next_stage_id)
            else:
                stage_metadata = getattr(self, "stage_metadata", None)
                meta = stage_metadata[next_stage_id] if stage_metadata and next_stage_id < len(stage_metadata) else None
                src_candidates = getattr(meta, "engine_input_source", None)
                prev_stage_id = int(src_candidates[0]) if src_candidates else next_stage_id - 1
            for route_stage_id in (prev_stage_id, next_stage_id):
                try:
                    pinned_replica_id = self._session_route(route_stage_id, req_state)
                    if pinned_replica_id is not None:
                        self.stage_pools[route_stage_id].bind_request_to_replica(request_id, pinned_replica_id)
                except StageUnavailableError:
                    await self._fail_request_dead_stage(request_id, route_stage_id)
                    return False
            if next_stage_id == 2 and pinned_replica_id is None and not req_state.session_owned:
                pinned_replica_id = next_pool.select_code2wav_replica(request_id)
            route_kwargs: dict[str, Any] = {} if pinned_replica_id is None else {"pinned_replica_id": pinned_replica_id}
            stamp_downstream_stage_submit(
                req_state,
                next_stage_id,
                next_pool,
                already_submitted=False,
                after_submit=False,
            )
            _t_submit_start = _time.perf_counter()

            if next_pool.stage_type == "diffusion":
                submit_kwargs = self._diffusion_submit_kwargs(
                    request_id,
                    next_stage_id - 1,
                    self.stage_metadata[next_stage_id],
                    req_state,
                )
                submitted = await self._dispatch_or_fail_request(
                    lambda: next_pool.submit_initial(
                        request_id,
                        req_state,
                        req_state.prompt,
                        submit_kwargs=submit_kwargs,
                        **route_kwargs,
                    ),
                    stage_id=next_stage_id,
                    req_id=identity.request_id,
                    owner=(req_state, identity),
                    operation="async-chunk prewarm",
                )
            else:
                from vllm_omni.distributed.omni_connectors.adapter import compute_talker_prompt_ids_length

                try:
                    next_prompt_len = max(1, compute_talker_prompt_ids_length(prompt_token_ids))
                except Exception:
                    next_prompt_len = max(1, len(prompt_token_ids))
                # A stage may size its own prewarmed placeholder prompt via
                # hf_overrides.async_chunk_prewarm_prompt_len (e.g. a talker
                # whose engine positions must cover a speaker-prompt prefill;
                # the model validates the value and reports the right one on
                # mismatch).
                prewarm_len = getattr(
                    getattr(next_pool.stage_vllm_config, "model_config", None),
                    "hf_config",
                    None,
                )
                prewarm_len = getattr(prewarm_len, "async_chunk_prewarm_prompt_len", None)
                if prewarm_len is not None and int(prewarm_len) > 1:
                    next_prompt_len = int(prewarm_len)

                original_prompt = req_state.prompt
                if isinstance(original_prompt, dict):
                    from vllm_omni.engine.request_snapshot import copy_request_snapshot

                    # The placeholder replaces the prompt and multimodal fields,
                    # so they are not copied (multimodal inputs can be megabytes).
                    # additional_information is serialized below, which copies
                    # tensor bytes; its containers are copied, its tensors shared.
                    memo: dict[int, Any] = {}
                    base_input = copy_request_snapshot(
                        {k: v for k, v in original_prompt.items() if k not in _PREWARM_UNCOPIED_PROMPT_KEYS},
                        memo,
                    )
                    if "additional_information" in original_prompt:
                        raw_additional_info = original_prompt["additional_information"]
                        if isinstance(raw_additional_info, dict) and "deferred_multi_modal_data" in raw_additional_info:
                            # Deferred visuals belong to the raw prompt for stage handoff,
                            # not to prewarmed downstream wire placeholders.
                            raw_additional_info = {
                                k: v for k, v in raw_additional_info.items() if k != "deferred_multi_modal_data"
                            }
                        base_input["additional_information"] = copy_request_snapshot(
                            raw_additional_info,
                            memo,
                            shared_types=(torch.Tensor,),
                        )
                        additional_information = base_input["additional_information"]
                        if isinstance(additional_information, dict):
                            for key in list(additional_information):
                                if key == "input_stream" or key.startswith("input_stream."):
                                    additional_information.pop(key)
                else:
                    base_input = {}

                base_input["prompt_token_ids"] = [0] * next_prompt_len
                base_input["multi_modal_data"] = None
                base_input["mm_processor_kwargs"] = None
                downstream_resumable = self._prewarm_downstream_resumable(next_stage_id, entry_request, req_state)
                # Session-owned and resumable requests keep their downstream
                # request across turns, so they stay on the chunk-0 path.
                if attach_prewarm_payload and not req_state.session_owned and not downstream_resumable:
                    # Pass the original prompt: base_input has already dropped
                    # multi_modal_data, which the payload function may read.
                    payload = _attach_async_chunk_prewarm_payload(
                        base_input,
                        req_state.prompt,
                        next_pool.stage_client,
                        request_id,
                        next_stage_id,
                    )
                    if payload and not route_kwargs and next_pool.route_by_reference:
                        ref = payload.get("ref_audio")
                        if isinstance(ref, torch.Tensor) and ref.device.type == "cpu":
                            replica = next_pool.select_reference_replica(request_id, ref)
                            if replica is not None:
                                route_kwargs["pinned_replica_id"] = replica
                request = build_engine_core_request_from_tokens(
                    request_id=request_id,
                    prompt=base_input,
                    params=params,
                    model_config=next_pool.stage_vllm_config.model_config,
                    resumable=downstream_resumable,
                )
                request.payload_sender_info = self._build_payload_sender_info(
                    next_stage_id - 1, request_id=request_id, req_state=req_state
                )
                request.external_req_id = request.request_id
                submitted = await self._dispatch_or_fail_request(
                    lambda: next_pool.submit_initial(
                        request_id,
                        req_state,
                        request,
                        prompt_text=None,
                        **route_kwargs,
                    ),
                    stage_id=next_stage_id,
                    req_id=identity.request_id,
                    owner=(req_state, identity),
                    operation="async-chunk prewarm",
                )

            if not submitted:
                return False

            # The guard swallows submit_initial's return value; the pool binding
            # it recorded carries the same replica.
            bound_replica_id = next_pool.get_bound_replica_id(request_id)
            if not self._commit_stage_submission(
                identity,
                next_stage_id,
                bound_replica_id if bound_replica_id is not None else 0,
                req_state,
                next_pool,
                already_submitted=False,
            ):
                return False

            if req_state.pending_upstream_first_audio is not None or req_state.upstream_first_audio:
                await self._flush_upstream_first_audio(req_state)
                if not self._registration_current(req_state, identity):
                    return False

            # async_chunk pre-submit fires per stage edge (N-1 -> N). Source
            # replica is stage 0's bound replica (single-replica thinker in
            # all current configs); fall back to 0 if unknown.
            _tx_ms = (_time.perf_counter() - _t_submit_start) * 1000.0
            src_replica = self.stage_pools[next_stage_id - 1].get_bound_replica_id(request_id)
            self._emit_tx_edge(
                from_stage=next_stage_id - 1,
                from_replica=src_replica if src_replica is not None else 0,
                to_stage=next_stage_id,
                to_pool=next_pool,
                request_id=request_id,
                tx_ms=_tx_ms,
            )

        return True

    def _maybe_attach_native_kv_transfer_params(
        self,
        req_state: OrchestratorRequestState,
        prompt: Any,
    ) -> None:
        source_stage_id = 0
        if source_stage_id + 1 > req_state.final_stage_id:
            return
        config = getattr(self.stage_pools[source_stage_id].stage_vllm_config, "kv_transfer_config", None)
        if getattr(config, "kv_role", None) != "kv_producer":
            return
        if self.stage_metadata[source_stage_id + 1].stage_type != "diffusion":
            return

        from vllm_omni.diffusion.diffusion_kv.kv_connector import build_source_kv_transfer_params, mint_transfer_id

        transfer_id = mint_transfer_id(req_state.request_id)
        req_state.native_kv_transfer_id = transfer_id
        params = build_source_kv_transfer_params(
            transfer_id=transfer_id,
            remote_engine_id=None,
            remote_bootstrap_addr=None,
        )
        for sampling in (req_state.sampling_params_list[source_stage_id], prompt.sampling_params):
            sampling.extra_args = {**(sampling.extra_args or {}), "kv_transfer_params": params}

    def _diffusion_submit_kwargs(
        self,
        request_id: str,
        source_stage_id: int,
        next_metadata: StageMetadata,
        req_state: OrchestratorRequestState,
        output: Any = None,
    ) -> DiffusionSubmitKwargs:
        source_stage_ids = list(next_metadata.engine_input_source or [source_stage_id])
        if req_state.native_kv_transfer_id is None:
            return {"kv_sender_info": self._build_kv_sender_info(source_stage_ids, request_id=request_id)}
        if output is None:
            raise NativeKVHandoffError("Native KV handoff requires one completed AR source")
        from vllm_omni.diffusion.diffusion_kv.kv_connector import (
            bootstrap_addr_from_kv_transfer_config,
            build_target_kv_transfer_params,
        )

        source = self.stage_pools[source_stage_id].get_bound_client(request_id)
        config = getattr(getattr(source, "vllm_config", None), "kv_transfer_config", None)
        if source is None or config is None:
            raise NativeKVHandoffError(
                f"Native KV handoff for {request_id}: bound AR replica or its KV configuration is unavailable"
            )
        params = getattr(output, "kv_transfer_params", None)
        if not params or "num_transfer_tokens" not in params:
            raise NativeKVHandoffError("AR source completed without native KV transfer metadata")
        return {
            "kv_transfer_params": build_target_kv_transfer_params(
                source_params=params,
                remote_engine_id=config.engine_id,
                remote_bootstrap_addr=bootstrap_addr_from_kv_transfer_config(config),
            )
        }

    def _build_kv_sender_info(
        self,
        sender_stage_ids: list[int],
        *,
        request_id: str | None = None,
    ) -> dict[int, dict[str, Any]] | None:
        """Build per-request sender info for diffusion KV-transfer receivers."""
        sender_infos: dict[int, dict[str, Any]] = {}
        for sender_stage_id in dict.fromkeys(sender_stage_ids):
            if sender_stage_id < 0 or sender_stage_id >= len(self.stage_pools):
                continue

            sender_pool = self.stage_pools[sender_stage_id]
            sender_stage = sender_pool.get_bound_client(request_id) if request_id is not None else None
            if sender_stage is None:
                sender_stage = sender_pool.stage_client
            get_sender_info = getattr(sender_stage, "get_kv_sender_info", None)
            if not callable(get_sender_info):
                continue

            sender_info = get_sender_info()
            if not sender_info:
                logger.warning(
                    "[Orchestrator] Stage-%s has no KV sender info available",
                    sender_stage_id,
                )
                continue

            sender_infos[sender_stage_id] = sender_info

        return sender_infos or None

    def _build_payload_sender_info(
        self,
        sender_stage_id: int,
        *,
        request_id: str,
        req_state: OrchestratorRequestState | None = None,
    ) -> PayloadSenderInfo | None:
        if sender_stage_id < 0 or sender_stage_id >= len(self.stage_pools):
            return None
        sender_pool = self.stage_pools[sender_stage_id]
        if req_state is not None:
            pinned_replica_id = self._session_route(sender_stage_id, req_state)
            if pinned_replica_id is not None:
                sender_pool.bind_request_to_replica(request_id, pinned_replica_id)
        # NOTE: we return a dict in the common case, or raw bytes in the run case
        return sender_pool.get_payload_sender_info(request_id)

    # ---- Shutdown / lifecycle ----

    def _shutdown_stages(self) -> None:
        """Shutdown all stage pools."""
        if self._stages_shutdown:
            return

        self._stages_shutdown = True
        if self._stat_logger is not None:
            for engine_idx in self._stage_replica_to_engine_idx.values():
                self._stat_logger.remove_stage_post_warmup_memory(engine_idx=engine_idx)
        total = sum(pool.live_num_replicas for pool in self.stage_pools)
        logger.info("[Orchestrator] Shutting down all %d client(s)", total)
        for pool in self.stage_pools:
            for replica_id in pool.live_replica_ids():
                pool.shutdown_replica(replica_id)


class Orchestrator(OrchestratorBase):
    """Turn-based orchestrator: admits ``add_request`` / streaming / companion / interaction messages."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Orchestrator:
        if cls is Orchestrator and native_control() is not None:
            from vllm_omni.engine._native_orchestrator import RustOrchestrator

            return object.__new__(RustOrchestrator)
        return object.__new__(cls)

    def _background_tasks(self) -> list[Coroutine[Any, Any, None]]:
        return [*super()._background_tasks(), self._interaction_worker()]

    async def _interaction_worker(self) -> None:
        # Keep interaction order, without holding up playback feedback or aborts
        # while a worker RPC waits for the current GPU chunk to finish.
        async def consume() -> None:
            while True:
                interaction, owner = await self._interaction_queue.get()
                if self._registration_current(*owner):
                    await self._handle_interaction(interaction)
                else:
                    logger.info(
                        "[Orchestrator] Dropping interaction queued for a superseded req %s", interaction.request_id
                    )

        consumer = asyncio.create_task(consume())
        shutdown = asyncio.create_task(self._shutdown_event.wait())
        try:
            done, _ = await asyncio.wait({consumer, shutdown}, return_when=asyncio.FIRST_COMPLETED)
            if consumer in done:
                await consumer
        finally:
            consumer.cancel()
            shutdown.cancel()
            await asyncio.gather(consumer, shutdown, return_exceptions=True)

    async def _dispatch_message(self, msg: EngineQueueMessage) -> bool:
        # Callers can edit a run payload's type field, so route it by class.
        if isinstance(msg, NextStageInputMessage):
            await self._handle_next_stage_input(msg)
            return True
        msg_type = getattr(msg, "type")
        if msg_type == "add_request":
            await self._handle_add_request(cast(StageSubmissionMessage, msg))
        elif msg_type == "streaming_update":
            await self._handle_streaming_update(cast(StageSubmissionMessage, msg))
        elif msg_type == "append_text":
            await self._handle_append_text(cast(TextInputUpdate, msg))
        elif msg_type == "add_companion_request":
            await self._handle_add_companion(cast(AddCompanionRequestMessage, msg))
        elif msg_type == "interaction":
            await self._enqueue_interaction(cast(InteractionMessage, msg))
        else:
            return False
        return True

    async def _handle_append_text(self, append: TextInputUpdate) -> None:
        state = self.request_states.get(append.request_id)
        if state is None:
            await self.output_async_queue.put(
                ErrorMessage(
                    request_id=append.request_id,
                    error="No active request for text input append",
                    fatal=False,
                    status_code=400,
                )
            )
        else:
            await self._dispatch_or_fail_request(
                lambda: self.stage_pools[state.entry_stage_id].append_text(append),
                req_id=state.request_id,
                stage_id=state.entry_stage_id,
                operation="append_text",
            )

    async def _enqueue_interaction(self, interaction: InteractionMessage) -> None:
        try:
            self._interaction_queue.put_nowait((interaction, self._failure_owner(interaction.request_id)))
        except asyncio.QueueFull:
            # This is a request-scoped failure: terminate the overloaded
            # stream rather than silently dropping camera commands. No
            # event_id: an event-scoped rejection would keep the stream.
            await self.output_async_queue.put(
                ErrorMessage(
                    error="Too many pending interactions",
                    fatal=False,
                    request_id=interaction.request_id,
                    stage_id=0,
                )
            )

    async def _fail_if_cannot_submit(self, req_id: str, stage_id: int, *, is_run_request: bool) -> bool:
        """Fail the request if it can't be submitted to `stage_id`; return whether it failed."""
        if not self.stage_pools[stage_id].live_replica_ids():
            # The stage lost all replicas between the HTTP-layer errored check and
            # dispatch. Request-state cleanup is a no-op before registration,
            # but binding cleanup still releases any explicit-route reservation.
            await self._fail_request_dead_stage(req_id, stage_id)
            return True
        if is_run_request and self.async_chunk:
            await self._fail_request_client_error(
                req_id, stage_id, "Async chunking is not supported for individual stage processing"
            )
            return True
        return False

    async def _handle_next_stage_input(self, msg: NextStageInputMessage) -> None:
        """Submit a next stage input returned by an earlier request as a new request at its receiver stage."""
        req_id = msg.request_id
        if getattr(self, "_native_abort_latches", None):
            await self._await_native_abort(req_id)
        receiver_stage_id = msg.receiver_stage_id
        try:
            msg.ensure_valid([metadata.stage_type for metadata in self.stage_metadata])
        except ValueError as exc:
            await self._fail_request_client_error(req_id, receiver_stage_id, str(exc))
            return
        if msg.requested_replica_id is not None:
            try:
                self.stage_pools[receiver_stage_id].reserve_requested_replica(req_id, msg.requested_replica_id)
            except OmniClientError as exc:
                await self._fail_request_client_error(
                    req_id,
                    receiver_stage_id,
                    str(exc),
                    status_code=exc.status_code,
                    error_type=exc.error_type,
                )
                return
        lifecycle = self._native_lifecycle
        stale_metadata: bool | None = None
        if lifecycle is not None:
            plan = lifecycle.plan_continuation(
                self, receiver_stage_id=receiver_stage_id, num_stages=self.num_stages, async_chunk=self.async_chunk
            )
            if plan.failure is not None:
                await self._apply_lifecycle_failure(req_id, plan.failure)
                return
            final_stage_id = plan.final_stage_id
            yield_stage_id = plan.yield_stage_id
            stale_metadata = plan.stale_metadata
        else:
            if await self._fail_if_cannot_submit(req_id, receiver_stage_id, is_run_request=True):
                return

            # TODO (Alex): Current run requests always end at the last stage, but this should
            # be determinable from output modalities, e.g., thinker vs code2wav for qwen3omni
            final_stage_id = self.num_stages - 1
            yield_stage_id = receiver_stage_id if receiver_stage_id < final_stage_id else None
        requests = cast(list[OmniEngineCoreRequest], msg.requests)
        req_state = OrchestratorRequestState(
            request_id=req_id,
            prompt=msg.prompt,
            sampling_params_list=msg.sampling_params_list,
            final_stage_id=final_stage_id,
            entry_stage_id=receiver_stage_id,
            final_output_stage_ids={final_stage_id},
            yield_stage_id=yield_stage_id,
            yield_stage_output=msg.stage_output,
            request_timestamp=_time.time(),
        )
        self.request_states[req_id] = req_state
        self._register_running_request(req_state)
        # Ensure LLM stages update core engine request metadata that's now stale
        if lifecycle is not None:
            if stale_metadata is not None:
                _update_stale_request_metadata(requests, req_id, return_stage_payload=stale_metadata)
        elif self.stage_pools[receiver_stage_id].stage_type == "llm":
            # Like the entry stage, a yielding stage returns its payload when the next stage takes a full payload.
            return_stage_payload = (
                yield_stage_id is not None and self.stage_pools[yield_stage_id + 1].takes_full_payload_input
            )
            _update_stale_request_metadata(requests, req_id, return_stage_payload=return_stage_payload)
        await self._dispatch_or_fail_request(
            lambda: self._submit_to_stage(
                req_id,
                req_state,
                msg.requests,
                source_stage_id=msg.source_stage_id,
                source_replica_id=None,
                receiver_stage_id=receiver_stage_id,
                already_submitted=False,
                t_submit_start=_time.perf_counter(),
                submit_kwargs=msg.submit_kwargs,
                requested_replica_id=msg.requested_replica_id,
            ),
            req_id=req_id,
            stage_id=receiver_stage_id,
            operation="next_stage_input",
        )

    def _native_mrv2_receiver_stage(self, final_stage_id: int) -> int | None:
        """First downstream stage without native streaming-session support on MRv2.

        A stage whose pipeline declares ``supports_duplex_mrv2`` owns a V2
        streaming-prompt implementation, so resumable prompts may cross it.
        """
        for stage_id in range(1, min(final_stage_id, len(self.stage_pools) - 1) + 1):
            vllm_config = getattr(self.stage_pools[stage_id], "stage_vllm_config", None)
            model_config = getattr(vllm_config, "model_config", None)
            if uses_native_mrv2_data_plane(model_config) and not getattr(model_config, "supports_duplex_mrv2", False):
                return stage_id
        return None

    def _feeds_per_sample_kv_stage(self, stage_id: int, final_stage_id: int) -> bool:
        """Whether ``stage_id`` sends one KV per sample to the diffusion stage that ends the request."""
        # Async-chunk prewarm submits the diffusion stage before the sample count is known.
        return (
            not self.async_chunk
            and final_stage_id == stage_id + 1
            and self.stage_pools[stage_id].per_sample_kv
            and self.stage_pools[final_stage_id].stage_type == "diffusion"
        )

    def _per_sample_kv_limit(self, stage_id: int) -> float:
        """Largest n for a per-sample KV request: the sending stage's ``max_num_seqs``."""
        scheduler_config = getattr(self.stage_pools[stage_id].stage_vllm_config, "scheduler_config", None)
        max_num_seqs = getattr(scheduler_config, "max_num_seqs", None)
        return float("inf") if max_num_seqs is None else int(max_num_seqs)

    def _streaming_input_rejection(self, stage_id: int, final_stage_id: int) -> str | None:
        """Why the stage models and configs reject streaming (resumable) input; ``None`` if they accept it.

        Both control backends call this adapter at the same admission step, so
        model-specific support is resolved only here.
        """
        active_configs = [
            getattr(self.stage_pools[index], "stage_vllm_config", None)
            for index in range(stage_id, min(final_stage_id + 1, len(self.stage_pools)))
        ]
        entry_spec_config = getattr(active_configs[0], "speculative_config", None)
        native_resume = (
            entry_spec_config is not None
            and entry_spec_config.method == "dflash"
            and all(
                uses_native_qwen3_omni_resumable(getattr(config, "model_config", None))
                and not getattr(getattr(config, "scheduler_config", None), "async_scheduling", False)
                for config in active_configs
            )
        )
        # Thinker-only requests have no cross-stage speech spans.
        if final_stage_id > stage_id:
            for active_stage_id in range(stage_id, min(final_stage_id, len(self.stage_pools) - 1) + 1):
                vllm_config = getattr(self.stage_pools[active_stage_id], "stage_vllm_config", None)
                model_config = getattr(vllm_config, "model_config", None)
                hf_config = getattr(model_config, "hf_config", None)
                spec_config = getattr(vllm_config, "speculative_config", None)
                if getattr(hf_config, "model_type", None) != "qwen3_omni_moe":
                    continue
                if spec_config is None or spec_config.method != "dflash":
                    continue
                if (
                    self.async_chunk
                    and active_stage_id == stage_id
                    and (native_resume or not uses_native_mrv2_data_plane(model_config))
                    and not getattr(getattr(vllm_config, "scheduler_config", None), "async_scheduling", False)
                    and not getattr(getattr(vllm_config, "cache_config", None), "enable_prefix_caching", False)
                    and self._stage_receives_async_chunks(stage_id + 1)
                ):
                    continue
                return (
                    f"streaming (resumable) input is not supported with Qwen3-Omni DFlash on stage "
                    f"{active_stage_id} in this configuration; speech requires async_chunk, "
                    "synchronous Thinker scheduling and disabled Thinker prefix caching"
                )
        mrv2_stage_id = self._native_mrv2_receiver_stage(final_stage_id)
        if mrv2_stage_id is not None and not native_resume:
            return (
                f"streaming (resumable) input is not supported: stage {mrv2_stage_id} supports turn-based "
                "requests only. Select a deployment with duplex support for that stage."
            )
        return None

    async def _handle_add_request(self, msg: StageSubmissionMessage) -> None:
        """Handle an add_request message from the main thread."""
        stage_id = msg.entry_stage_id
        request_id = msg.request_id
        if getattr(self, "_native_abort_latches", None):
            await self._await_native_abort(request_id)
        prompt = msg.prompt
        original_prompt = msg.original_prompt
        sampling_params_list = msg.sampling_params_list
        if not sampling_params_list:
            raise ValueError(f"Missing sampling params for stage 0. Got {len(sampling_params_list)} stage params.")
        final_stage_id = msg.final_stage_id
        final_output_stage_ids = set(msg.final_output_stage_ids or [final_stage_id])
        sampling_params_list = [_without_per_sample_kv_count(params) for params in sampling_params_list]

        # Before registration, only the submission message owns the artifact
        # dirs; state-based failure cleanup cannot find them yet.
        artifact_dirs = msg.request_artifact_dirs or []
        if msg.requested_replica_id is not None:
            try:
                self.stage_pools[stage_id].reserve_requested_replica(request_id, msg.requested_replica_id)
            except OmniClientError as exc:
                cleanup_request_artifact_dirs(artifact_dirs)
                await self._fail_request_client_error(
                    request_id,
                    stage_id,
                    str(exc),
                    status_code=exc.status_code,
                    error_type=exc.error_type,
                )
                return
        lifecycle = self._native_lifecycle
        if lifecycle is not None:
            rejection = lifecycle.admit(
                self,
                sampling_params_list,
                entry_stage_id=stage_id,
                final_stage_id=final_stage_id,
                resumable=bool(getattr(prompt, "resumable", False)),
                run_request=msg.yield_stage_id is not None,
                async_chunk=self.async_chunk,
            )
            if rejection is not None:
                if rejection.release_artifacts_first:
                    cleanup_request_artifact_dirs(artifact_dirs)
                await self._apply_lifecycle_failure(request_id, rejection.failure)
                if not rejection.release_artifacts_first:
                    cleanup_request_artifact_dirs(artifact_dirs)
                return
        else:
            if await self._fail_if_cannot_submit(request_id, stage_id, is_run_request=msg.yield_stage_id is not None):
                cleanup_request_artifact_dirs(artifact_dirs)
                return

            if getattr(prompt, "resumable", False):
                reason = self._streaming_input_rejection(stage_id, final_stage_id)
                if reason is not None:
                    cleanup_request_artifact_dirs(artifact_dirs)
                    await self._fail_request_client_error(request_id, stage_id, reason)
                    return

            # The stage pool fans out n > 1 on any LLM stage, but only the entry stage's samples have a consumer.
            for later_stage_id in range(stage_id + 1, min(final_stage_id, len(sampling_params_list) - 1) + 1):
                later_n = getattr(sampling_params_list[later_stage_id], "n", 1) or 1
                if later_n > 1:
                    cleanup_request_artifact_dirs(artifact_dirs)
                    await self._fail_request_client_error(
                        request_id,
                        stage_id,
                        f"n > 1 is supported only on the entry stage {stage_id}; "
                        f"stage {later_stage_id} has n={later_n}",
                    )
                    return
            entry_params = sampling_params_list[stage_id]
            entry_n = getattr(entry_params, "n", 1) or 1
            if entry_n > 1:
                reason = None
                # An LLM stage returns its n samples as one output; later stages cannot take one input per sample,
                # except a diffusion stage that receives one KV per sample from this stage.
                if final_stage_id != stage_id and not self._feeds_per_sample_kv_stage(stage_id, final_stage_id):
                    reason = (
                        f"n > 1 is supported only when stage {stage_id} gives the final output; this request continues "
                        f"to stage {final_stage_id}"
                    )
                # The diffusion stage holds every sample's KV prefix at once: no more samples than the
                # sending stage runs requests at a time.
                elif final_stage_id != stage_id and entry_n > (limit := self._per_sample_kv_limit(stage_id)):
                    reason = f"n={entry_n} exceeds stage {stage_id}'s max_num_seqs={limit} for per-sample KV transfer"
                # Streaming-input errors take the segment path, which does not resolve samples to their request.
                elif getattr(prompt, "resumable", False):
                    reason = "n > 1 is not supported for streaming (resumable) input"
                # Output watermarking tracks the request, not its samples.
                elif self.stage_pools[stage_id].will_watermark(entry_params):
                    reason = f"n > 1 is not supported with output watermarking on stage {stage_id}"
                if reason is not None:
                    cleanup_request_artifact_dirs(artifact_dirs)
                    await self._fail_request_client_error(request_id, stage_id, reason)
                    return

        logger.debug(
            "[Orchestrator] _handle_add_request: stage=%s req=%s "
            "prompt_type=%s original_prompt_type=%s final_stage=%s "
            "num_sampling_params=%d",
            stage_id,
            request_id,
            type(prompt).__name__,
            type(original_prompt).__name__,
            final_stage_id,
            len(sampling_params_list),
        )

        req_state = OrchestratorRequestState(
            request_id=request_id,
            prompt=original_prompt,
            sampling_params_list=sampling_params_list,
            final_stage_id=final_stage_id,
            entry_stage_id=stage_id,
            final_output_stage_ids=final_output_stage_ids,
            yield_stage_id=msg.yield_stage_id,
            request_timestamp=float(msg.request_timestamp or _time.time()),
            mm_features=getattr(prompt, "mm_features", None),
            request_artifact_dirs=set(msg.request_artifact_dirs or ()),
            trace=RequestTrace(self.tracer, request_id, msg.trace_headers) if self.tracer is not None else None,
        )
        self.request_states[request_id] = req_state
        owner = (req_state, self._capture_registration(req_state, request_id))
        self._maybe_attach_native_kv_transfer_params(req_state, prompt)
        self._register_running_request(req_state)
        for role, companion_id in (msg.cfg_companion_ids or {}).items():
            self._cfg_tracker.register_companion(request_id, role, companion_id)
        req_state.streaming.enabled = bool(getattr(prompt, "resumable", False))
        enqueue_ts = msg.enqueue_ts
        if enqueue_ts > 0:
            req_state.pipeline_timings["queue_wait_ms"] = (_time.perf_counter() - enqueue_ts) * 1000.0
        preprocess_ms = msg.preprocess_ms
        if preprocess_ms > 0:
            req_state.pipeline_timings["preprocess_ms"] = preprocess_ms
        input_guard = self._stage_input_submission(stage_id) if stage_id != 0 else nullcontext()
        async with input_guard as mark_submitting:
            expected_replica_id = None
            if stage_id != 0:
                _t_preprocess = _time.perf_counter()
                preprocessing_started = False
                try:
                    expected_replica_id = self._preselect_stage_mm_cache_replica(request_id, stage_id, prompt)
                    preprocessing_started = True
                    prompt = await self._build_entry_stage_request(
                        request_id,
                        stage_id,
                        prompt,
                        req_state,
                        lora_request=msg.lora_request,
                        replica_id=expected_replica_id,
                    )
                except StageUnavailableError:
                    if self._registration_current(*owner):
                        await self._fail_request_dead_stage(request_id, stage_id)
                    return
                except OmniClientError as exc:
                    if preprocessing_started:
                        await asyncio.to_thread(self._clear_stage_input_cache, stage_id)
                    if not self._registration_current(*owner):
                        return
                    # Preserve request-scoped metadata both when preselection
                    # revalidates a disappeared explicit replica and when the
                    # input processor raises another OmniClientError.
                    logger.warning("[Orchestrator] req=%s: stage-%s rejected the prompt: %s", request_id, stage_id, exc)
                    await self._fail_request_client_error(
                        request_id,
                        stage_id,
                        str(exc),
                        status_code=exc.status_code,
                        error_type=exc.error_type,
                    )
                    return
                except (ValueError, VLLMClientError) as exc:
                    await asyncio.to_thread(self._clear_stage_input_cache, stage_id)
                    if not self._registration_current(*owner):
                        return
                    # Rejected input fails only this request, as at stage 0.
                    logger.warning("[Orchestrator] req=%s: stage-%s rejected the prompt: %s", request_id, stage_id, exc)
                    await self._fail_request_client_error(request_id, stage_id, str(exc))
                    return
                if not self._registration_current(*owner):
                    await asyncio.to_thread(self._clear_stage_input_cache, stage_id)
                    return
                req_state.pipeline_timings["preprocess_ms"] = (_time.perf_counter() - _t_preprocess) * 1000.0
            stamp_stage_submit(req_state, stage_id, refresh=True)
            if mark_submitting is not None:
                mark_submitting()
            if not await self._dispatch_or_fail_request(
                lambda: self.stage_pools[stage_id].submit_initial(
                    request_id,
                    req_state,
                    prompt,
                    prompt_text=msg.output_prompt_text,
                    expected_replica_id=expected_replica_id,
                    requested_replica_id=msg.requested_replica_id,
                ),
                req_id=request_id,
                stage_id=stage_id,
                operation="add_request",
                owner=owner,
            ):
                if stage_id != 0:
                    await asyncio.to_thread(self._clear_stage_input_cache, stage_id)
                return

        if self.async_chunk and final_stage_id > stage_id:
            await self._prewarm_async_chunk_stages(
                request_id, prompt, req_state, attach_prewarm_payload=True, submission=owner[1]
            )

    async def _handle_streaming_update(self, msg: StageSubmissionMessage) -> None:
        """Handle a streaming_update message for an existing request."""
        request_id = msg.request_id
        request = msg.prompt
        final_stage_id = msg.final_stage_id
        req_state = self.request_states.get(request_id)
        if req_state is None:
            # Streaming updates always follow the first-chunk add_request
            # through the same ordered submission queue, so an unknown id
            # here can only mean the request already finished or was
            # aborted (e.g. the client disconnected). Re-adding it would
            # resurrect a headless session that keeps cycling through the
            # stages with nobody consuming its outputs (issue #4271).
            logger.warning(
                "[Orchestrator] streaming_update for unknown req=%s; dropping (request finished or aborted)",
                request_id,
            )
            return

        owner = (req_state, self._capture_registration(req_state, request_id))
        stage_id = req_state.entry_stage_id
        if msg.sampling_params_list:
            req_state.sampling_params_list = [_without_per_sample_kv_count(p) for p in msg.sampling_params_list]

        req_state.streaming.enabled = True
        stamp_stage_submit(req_state, stage_id, refresh=True)
        if not await self._dispatch_or_fail_request(
            lambda: self.stage_pools[stage_id].submit_update(
                request_id,
                req_state,
                request,
                prompt_text=msg.output_prompt_text,
            ),
            req_id=request_id,
            stage_id=stage_id,
            operation="streaming_update",
            owner=owner,
        ):
            return

        if self.async_chunk and final_stage_id > stage_id:
            await self._prewarm_async_chunk_stages(request_id, request, req_state, submission=owner[1])

    async def _handle_add_companion(self, msg: AddCompanionRequestMessage) -> None:
        """Handle an add_companion_request message: submit companion to stage 0."""
        companion_id = msg.companion_id
        parent_id = msg.parent_id
        if getattr(self, "_native_abort_latches", None):
            await self._await_native_abort(companion_id, parent_id)
        role = msg.role
        companion_prompt = msg.prompt
        sampling_params_list = msg.sampling_params_list

        parent_state = self.request_states.get(parent_id)
        if parent_state is None:
            logger.info(
                "[Orchestrator] Dropping CFG companion %s (role=%s): parent %s is no longer active",
                companion_id,
                role,
                parent_id,
            )
            return

        self._cfg_tracker.register_companion(parent_id, role, companion_id)

        companion_state = OrchestratorRequestState(
            request_id=companion_id,
            prompt=companion_prompt,
            sampling_params_list=sampling_params_list,
            final_stage_id=0,
            final_output_stage_ids={0},
            request_timestamp=parent_state.request_timestamp,
            trace=(
                RequestTrace(self.tracer, companion_id, parent_state.trace.headers())
                if self.tracer is not None and parent_state.trace is not None
                else None
            ),
        )
        self.request_states[companion_id] = companion_state
        stamp_stage_submit(companion_state, 0, refresh=True)

        # A dead-stage failure is attributed to the parent request; its cleanup
        # also releases this companion.
        async def submit_companion() -> None:
            pinned_replica_id = self._session_route(0, parent_state)
            if pinned_replica_id is not None:
                self.stage_pools[0].bind_request_to_replica(companion_id, pinned_replica_id)
            route_kwargs: dict[str, Any] = {} if pinned_replica_id is None else {"pinned_replica_id": pinned_replica_id}
            await self.stage_pools[0].submit_initial(
                companion_id,
                companion_state,
                companion_prompt,
                prompt_text=msg.companion_prompt_text,
                # The parent has already been admitted when this FIFO message
                # is handled. Inherit its active binding so an explicit parent
                # route also colocates every CFG companion without giving the
                # companion a separate caller-selected route.
                affinity_request_id=parent_id,
                **route_kwargs,
            )

        if not await self._dispatch_or_fail_request(
            submit_companion,
            req_id=parent_id,
            stage_id=0,
            operation=f"companion {companion_id}",
            dispatch_req_id=companion_id,
        ):
            return

        logger.info(
            "[Orchestrator] CFG companion submitted: %s (role=%s, parent=%s, stage-0 replica-%s)",
            companion_id,
            role,
            parent_id,
            self.stage_pools[0].get_bound_replica_id(companion_id),
        )

    async def _handle_interaction(self, msg: InteractionMessage) -> None:
        """Handle a midway interaction for an active streaming diffusion request."""
        stage_id = 0
        request_id = msg.request_id
        event_id = msg.interaction.get("event_id")
        req_state = self.request_states.get(request_id)
        if req_state is None:
            logger.info("[Orchestrator] Dropping interaction for inactive req %s", request_id)
            await self.output_async_queue.put(
                ErrorMessage(
                    error=f"No active request for interaction: {request_id}",
                    fatal=False,
                    request_id=request_id,
                    event_id=event_id,
                    stage_id=stage_id,
                )
            )
            return

        owner = (req_state, self._capture_registration(req_state, request_id))

        async def submit() -> None:
            try:
                await self.stage_pools[stage_id].submit_interaction(request_id, msg.interaction)
            except (StageUnavailableError, EngineDeadError):
                raise
            except Exception as exc:
                if not self._registration_current(*owner):
                    return
                logger.info(
                    "[Orchestrator] Failed interaction for req %s: %s",
                    request_id,
                    exc,
                    exc_info=True,
                )
                await self.output_async_queue.put(
                    ErrorMessage(
                        error=f"Failed interaction for request {request_id}: {exc}",
                        fatal=False,
                        request_id=request_id,
                        event_id=event_id,
                        stage_id=stage_id,
                    )
                )

        await self._dispatch_or_fail_request(
            submit, req_id=request_id, stage_id=stage_id, operation="interaction", owner=owner
        )
