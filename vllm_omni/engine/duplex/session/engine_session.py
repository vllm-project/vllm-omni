# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The one duplex session state, owned by the engine-side ``DuplexSessionRunner``.

``DuplexEngineSession`` is the single session object: the input / response /
playback / conversation ledgers, the lease, the identity fence, the stage
request resources, the append sequencing, the model plugin's per-session state
(``model_state``) and the Realtime projection state (``projector``). There is
no cross-boundary fence protocol; ``session.fence`` is derived from the
session's own epoch/turn and ``accepted_fence`` is the monotonic high-water
mark of fences accepted for stage requests (``sync_fence()`` publishes the
current identity there).
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from vllm_omni.engine.duplex.config import (
    DuplexAssistantAudioTextMark,
    DuplexCapabilities,
    DuplexCommittedInput,
    DuplexContextViewPolicy,
    DuplexPlaybackCommitPolicy,
    DuplexPlaybackCursor,
    DuplexPlaybackView,
    DuplexSessionConfig,
    DuplexSessionState,
    DuplexTurnEventType,
    DuplexTurnState,
    ResponseCreateOptions,
    effective_function_call_retry_policy,
)
from vllm_omni.engine.duplex.contracts import DuplexFence, DuplexToolExchange
from vllm_omni.engine.duplex.events import TurnEvent
from vllm_omni.engine.duplex.json_utils import copy_json_value as _copy_metric_value
from vllm_omni.engine.duplex.session.action_ledger import ActionLedgerError, SessionActionLedger
from vllm_omni.engine.duplex.session.context_ledger import DuplexContextLedger
from vllm_omni.engine.duplex.session.context_view import DuplexHistoryView
from vllm_omni.engine.duplex.session.context_view import render_history_view as render_context_view
from vllm_omni.engine.duplex.session.history_snapshot import DuplexHistorySnapshot, copy_history_message
from vllm_omni.engine.duplex.session.lease import (
    DuplexLeaseActivity,
    DuplexLeaseConfig,
    DuplexLeaseState,
)
from vllm_omni.engine.duplex.session.perf_ledger import SessionPerfLedger
from vllm_omni.metrics.stats import (
    DUPLEX_STAGE_TABLE_EXCLUDE,
    OrchestratorAggregator,
    StageRequestStats,
    _one_row_per_stage,
    _tpot_interval_weight,
)
from vllm_omni.metrics.utils import _as_int, _as_optional_int
from vllm_omni.protocol.duplex.action_records import STATUS_COMPLETED, DuplexActionRecordSet

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.plugin import DuplexModelSessionState
    from vllm_omni.engine.duplex.realtime_events import RealtimeProjectionState


def _default_lease() -> DuplexLeaseState:
    return DuplexLeaseState(config=DuplexLeaseConfig(), generation=0, last_activity=time.monotonic())


def _is_runtime_scalar(value: object) -> bool:
    # A container's metaclass can compare equal to a builtin scalar type.
    kind = type(value)
    return value is None or kind is str or kind is int or kind is float or kind is bool or kind is bytes


_STAGE_METRIC_ADDITIVE_FIELDS = (
    "num_tokens_in",
    "num_tokens_out",
    "stage_gen_time_ms",
    "postprocess_time_ms",
    "audio_generated_frames",
    "audio_duration_s",
    "image_pixels",
    "output_unit_count",
)
_STAGE_METRIC_FIRST_POSITIVE_FIELDS = (
    "serving_time_to_first_output_ms",
    "vllm_ttft_ms",
)
_STAGE_METRIC_INTERVAL_FIELDS = (
    ("inter_output_latencies_ms", "inter_output_latency_ms"),
    ("vllm_itls_ms", "vllm_itl_ms"),
)
_STAGE_METRIC_HANDLED_FIELDS = frozenset(
    {
        *_STAGE_METRIC_ADDITIVE_FIELDS,
        *_STAGE_METRIC_FIRST_POSITIVE_FIELDS,
        "vllm_tpot_ms",
        *(name for pair in _STAGE_METRIC_INTERVAL_FIELDS for name in pair),
    }
)


def _copy_runtime_value(value: object) -> object:
    """Copy mutable JSON-like runtime containers without aliasing session state."""
    value_type = type(value)
    if (
        value is None
        or value_type is str
        or value_type is int
        or value_type is float
        or value_type is bool
        or value_type is bytes
    ):
        return value
    if type(value) is dict:
        out: dict[object, object] = {}
        for key, item in value.items():
            ik = type(item)
            out[key] = (
                item
                if (item is None or ik is str or ik is int or ik is float or ik is bool or ik is bytes)
                else _copy_runtime_value(item)
            )
        return out
    if type(value) is list:
        out_list: list[object] = []
        append = out_list.append
        for item in value:
            ik = type(item)
            append(
                item
                if (item is None or ik is str or ik is int or ik is float or ik is bool or ik is bytes)
                else _copy_runtime_value(item)
            )
        return out_list
    if type(value) is tuple:
        if all(map(_is_runtime_scalar, value)):
            return value
        return tuple(_copy_runtime_value(item) for item in value)
    if type(value) is set:
        return {_copy_runtime_value(item) for item in value}
    if isinstance(value, list):
        return [_copy_runtime_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_runtime_value(item) for item in value)
    if isinstance(value, set):
        return {_copy_runtime_value(item) for item in value}
    if isinstance(value, dict | Mapping):
        return {key: _copy_runtime_value(item) for key, item in value.items()}
    return value


def _object_dict(**fields: object) -> dict[str, object]:
    return dict(fields)


def _copy_mapping(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    return {str(key): item for key, item in value.items()}


def _copy_list(value: object) -> list[object] | None:
    if not isinstance(value, list):
        return None
    return [item for item in value]


@dataclass
class InputBufferState:
    commit_seq: int = 0
    overlap_speech_ms: int = 0
    reserved_input_bytes: int = 0
    queued_input_bytes: int = 0
    pending_turns: int = 0


@dataclass
class ResponseState:
    active_request_id: str | None = None
    active_response_id: str | None = None
    active_response_turn_id: int | None = None
    active_response_input_commit_seq: int | None = None
    active_response_awaits_input_commit: bool = False
    last_response_id: str | None = None
    last_response_turn_id: int | None = None
    #: Overlapped-input: prior-turn Stage2/3 request ids still draining under
    #: their own ``response_id`` after the next turn opened a new response.
    draining_response_by_request: dict[str, str] = field(default_factory=dict)
    assistant_text_buffer: list[str] = field(default_factory=list)
    assistant_audio_text_marks: list[DuplexAssistantAudioTextMark] = field(default_factory=list)
    pending_options: ResponseCreateOptions | None = None
    active_config: DuplexSessionConfig | None = None
    stage_metrics: dict[str, dict[str, object]] = field(default_factory=dict)
    stage_metric_tpot_weighted_ms: dict[str, float] = field(default_factory=dict)
    stage_metric_tpot_weight: dict[str, int] = field(default_factory=dict)
    #: Running sums behind each interval mean, keyed by (stage id, list field).
    stage_metric_interval_sums: dict[tuple[str, str], float] = field(default_factory=dict)
    request_started_at_s_by_turn: dict[int, float] = field(default_factory=dict)
    ttft_ms_by_turn: dict[int, float] = field(default_factory=dict)
    ttft_origin_by_turn: dict[int, str] = field(default_factory=dict)
    active_response_request_started_at_s: float | None = None
    active_response_ttft_ms: float | None = None
    active_response_ttfp_ms: float | None = None
    active_response_ttft_origin: str | None = None


RESPONSE_REQUEST_MEASUREMENT_ORIGIN: dict[str, str] = {
    "ttft": (
        "accepted native-append start to first non-empty text output; "
        "pending turns keep the latest append before first output, so overlapping user speech shortens TTFT"
    ),
    "ttfp": (
        "accepted native-append start to first audio output; "
        "pending turns keep the latest append before first output, so overlapping user speech shortens TTFP"
    ),
}

PRE_PROTOCOL_FIRST_TEXT_TTFT_ORIGIN = (
    "accepted native-append start to first non-empty text "
    "(before protocol emission); pending turns keep the latest append before first output, "
    "so overlapping user speech shortens TTFT"
)


@dataclass
class PlaybackLedger:
    current: DuplexPlaybackCursor = field(default_factory=DuplexPlaybackCursor)
    by_response: dict[str, DuplexPlaybackCursor] = field(default_factory=dict)
    ack_received: bool = False
    rollback_cutoff_ms: int | None = None


@dataclass
class HistorySource:
    source_id: int
    # Keep identity alive until the source is explicitly forgotten.
    message: dict[str, object] = field(repr=False, compare=False)
    revision: int = 0
    item_id: str | None = None
    # Authoritative playback metadata also versions assistant-derived context,
    # even when an L1 rendering happens to retain exactly the same text.
    # It outlives disposable playback bookkeeping.
    hard_cutoff_ms: int | None = None
    time_s: float = 0.0
    tool_exchanges: tuple[DuplexToolExchange, ...] = ()


@dataclass
class ConversationHistory:
    messages: list[dict[str, object]] = field(default_factory=list)
    revision: int = 0
    next_source_id: int = 0
    # Keys are identities of live message dictionaries, never public item IDs.
    # Every non-placeholder insertion must call _track_history_message;
    # removing one must call _forget_history_message. Placeholders are untracked.
    sources: dict[int, HistorySource] = field(default_factory=dict)
    # Notifications without a history source (for example initial_user_text).
    unbound_user_items: int = 0
    # New and capacity-rejected inputs share the same source-scoped readiness.
    unanswered_user_source_ids: set[int] = field(default_factory=set)
    #: User turns that entered the session. Never rewinds.
    user_turn_seq: int = 0
    item_ids: dict[str, dict[str, object]] = field(default_factory=dict)
    history_item_placeholders: dict[str, dict[str, object]] = field(default_factory=dict)
    item_audio_text_marks: dict[str, list[DuplexAssistantAudioTextMark]] = field(default_factory=dict)
    # Preserve audio provenance with stored history after releasing its cursor.
    retired_audio_item_ids: set[str] = field(default_factory=set)
    pending_item_ids: dict[str, dict[str, object]] = field(default_factory=dict)
    pending_truncations_ms: dict[str, int] = field(default_factory=dict)
    hard_truncations_ms: dict[str, int] = field(default_factory=dict)
    # Original text, conservative character offset, evidence audio cutoff.
    heard_prefixes: dict[str, tuple[str, int, int]] = field(default_factory=dict)
    assistant_response_snapshots: dict[str, tuple[dict[str, object], tuple[DuplexAssistantAudioTextMark, ...], int]] = (
        field(default_factory=dict)
    )


class DuplexFenceMismatchError(RuntimeError):
    def __init__(self, expected: DuplexFence, actual: DuplexFence) -> None:
        super().__init__(f"duplex fence mismatch: expected {expected!r}, got {actual!r}")
        self.expected = expected
        self.actual = actual


@dataclass
class DuplexRequestResource:
    stage_id: int
    request_id: str
    fence: DuplexFence
    submitted: bool = False
    input_audio_part: dict[str, object] | None = field(default=None, repr=False)
    tool_history_anchor: tuple[int, int | None] | None = None


@dataclass
class DuplexInputAppend:
    seq: int
    turn_seq: int
    turn_id: int


@dataclass(frozen=True)
class DuplexAppendReservation:
    fence: DuplexFence
    base_fence: DuplexFence
    base_input_seq: int
    base_input_turn_seq: int
    base_append_turn_key: tuple[int, int, int] | None
    update: DuplexInputAppend


@dataclass
class DuplexEngineSession:
    """The one session state (see module docstring).

    Owned and mutated only by its ``DuplexSessionRunner`` on the orchestrator loop.
    """

    session_id: str
    config: DuplexSessionConfig
    capabilities: DuplexCapabilities = field(default_factory=DuplexCapabilities)
    state: DuplexSessionState = DuplexSessionState.OPEN
    turn_state: DuplexTurnState = DuplexTurnState.IDLE
    epoch: int = 0
    turn_id: int = 0
    lease: DuplexLeaseState = field(default_factory=_default_lease, repr=False)
    _clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    _runtime_config: dict[str, object] = field(default_factory=dict, repr=False)
    _cached_sampling_params: (
        tuple[
            object,
            tuple[object, ...],
            int,
            int,
            int,
            int,
            bool,
            tuple[object, ...],
            tuple[object, ...],
            tuple[tuple[str, ...] | None, ...],
        ]
        | None
    ) = field(default=None, init=False, repr=False)
    #: Bumped on every published session / runtime config change.
    config_generation: int = 0
    #: User session settings, separate from model-owned chunk/tool state.
    config_revision: int = 0
    #: Stage request ids reserved or submitted for this session, keyed by ``(stage_id, request_id)``.
    request_resources: dict[tuple[int, str], DuplexRequestResource] = field(default_factory=dict, repr=False)
    #: Highest fence accepted for a stage request (monotonic; reset of the append
    #: sequence happens when its epoch advances).
    accepted_fence: DuplexFence = field(default=None, repr=False)  # type: ignore[assignment]
    input_seq: int = 0
    input_turn_seq: int = 0
    _append_turn_key: tuple[int, int, int] | None = field(default=None, repr=False)
    _input: InputBufferState = field(default_factory=InputBufferState, repr=False)
    _response: ResponseState = field(default_factory=ResponseState, repr=False)
    #: Stage snapshots that arrived while no response was open. A stage whose
    #: output feeds the next stage rather than the client reports its metrics
    #: before the response those tokens end up in exists, so they are held here
    #: and folded into the first response that opens after them.
    _pending_stage_metrics: list[dict[str, dict[str, object]]] = field(default_factory=list, repr=False)
    _ended_response_stage_metrics: dict[str, dict[str, dict[str, object]]] = field(default_factory=dict, repr=False)
    _playback: PlaybackLedger = field(default_factory=PlaybackLedger, repr=False)
    _conversation: ConversationHistory = field(default_factory=ConversationHistory, repr=False)
    _context_ledger: DuplexContextLedger = field(default_factory=DuplexContextLedger, repr=False)
    model_state: DuplexModelSessionState | None = field(default=None, repr=False)
    projector: RealtimeProjectionState | None = field(default=None, repr=False)
    created_monotonic: float = field(default_factory=time.monotonic)
    #: Pipeline width for the per-response ``OrchestratorAggregator`` table.
    num_stages: int = 1
    #: Same serve ``log_stats`` gate as HTTP ``build_and_log_summary``.
    log_stats: bool = False
    _response_aggregator: OrchestratorAggregator | None = field(default=None, repr=False)
    #: ``StageRequestStats`` that arrived before ``begin_response`` (stage 0
    #: feeding TTS). Replayed onto the aggregator when the response opens.
    _pending_stage_request_stats: list[tuple[int, StageRequestStats]] = field(default_factory=list, repr=False)
    #: Server-side stage work and audio by turn and chunk (RFC #8325); None when
    #: the deployment does not collect session stats.
    perf: SessionPerfLedger | None = field(default=None, repr=False)
    # Per-session capture ledger; present when the session opened with capture on.
    actions: SessionActionLedger | None = field(default=None, repr=False)
    # Manager-installed spill target for sealed sets the retention window must
    # drop before the next seal; None keeps the ledger's loud overflow.
    capture_retention_sink: Callable[[DuplexActionRecordSet], None] | None = field(default=None, repr=False)
    # Responses begun in this session (monotone); mixed into the capture seed.
    capture_response_count: int = field(default=0)
    # Listening scopes begun in this session (monotone), and whether one is taking appends.
    capture_listening_scope_count: int = field(default=0)
    capture_listening_scope_open: bool = field(default=False)
    # One-shot seal status an accepted client cancel leaves for the next seal;
    # whichever of ``_cancel_active_response`` or ``barge_in`` consumes it clears it.
    capture_epoch_cause: str | None = field(default=None)
    # Deferred capture failure: state methods cannot await the close path, so
    # the next delivery fails the session with it.
    capture_pending_error: str | None = field(default=None)
    # The typed code of the pending capture failure.
    capture_pending_error_code: str | None = field(default=None)

    def __post_init__(self) -> None:
        self.config = self.config.with_output_capabilities(self.capabilities)
        self._runtime_config = _copy_runtime_value(self._runtime_config)  # type: ignore[assignment]
        if self.accepted_fence is None:
            self.accepted_fence = self.fence
        else:
            self.accept_fence(self.fence)
        if self.config.initial_user_text:
            # Seeded text is user input like any other: it waits for a response.
            self.notify_new_user_item()

    # ---- identity / fence ----

    @property
    def fence(self) -> DuplexFence:
        return DuplexFence(self.session_id, epoch=self.epoch, turn_id=self.turn_id)

    def sync_fence(self) -> DuplexFence:
        """Publish the current (epoch, turn_id) identity as the accepted fence."""
        fence = self.fence
        self.accept_fence(fence)
        return fence

    def _validate_fence(self, fence: DuplexFence) -> None:
        current = self.accepted_fence
        if fence.session_id != self.session_id:
            raise DuplexFenceMismatchError(current, fence)
        if fence.epoch < current.epoch or (fence.epoch == current.epoch and fence.turn_id < current.turn_id):
            raise DuplexFenceMismatchError(current, fence)

    def accept_fence(self, fence: DuplexFence) -> None:
        self._validate_fence(fence)
        if fence.epoch != self.accepted_fence.epoch:
            self.input_seq = 0
            self.input_turn_seq = 0
            self._append_turn_key = None
        self.accepted_fence = fence

    # ---- lease ----

    @property
    def lease_generation(self) -> int:
        return self.lease.generation

    def touch_lease(self, activity: DuplexLeaseActivity) -> None:
        self._validate_fence(self.fence)
        self.lease.touch(self._clock(), activity)

    def detach_lease(self) -> None:
        self._validate_fence(self.fence)
        self.lease.detach(self._clock())

    def resume_lease(self, *, expected_lease_generation: int, control_id: str | None = None) -> int:
        self._validate_fence(self.fence)
        return self.lease.resume(self._clock(), expected_generation=expected_lease_generation, control_id=control_id)

    def begin_lease_operation(self, fence: DuplexFence, operation_id: str) -> None:
        self._validate_fence(fence)
        self.lease.begin_operation(self._clock(), operation_id)

    def end_lease_operation(self, operation_id: str) -> None:
        self._validate_fence(self.fence)
        self.lease.end_operation(self._clock(), operation_id)

    # ---- stage request resources ----

    def reserve_stage_request(self, stage_id: int, request_id: str, *, fence: DuplexFence) -> None:
        self._validate_fence(fence)
        resource_key = (stage_id, request_id)
        existing = self.request_resources.get(resource_key)
        if existing is not None:
            if existing.fence.session_id != fence.session_id or existing.fence.epoch != fence.epoch:
                raise ValueError(f"Duplex request resource already reserved with different identity: {request_id}")
            return
        self.request_resources[resource_key] = DuplexRequestResource(
            stage_id=stage_id,
            request_id=request_id,
            fence=fence,
        )

    def bind_stage_request(self, stage_id: int, request_id: str, *, fence: DuplexFence) -> None:
        self.reserve_stage_request(stage_id, request_id, fence=fence)
        self.accept_fence(fence)
        resource = self.request_resources[(stage_id, request_id)]
        resource.fence = fence
        resource.submitted = True

    def stage_request_submitted(self, stage_id: int, request_id: str) -> bool:
        resource = self.request_resources.get((stage_id, request_id))
        return resource is not None and resource.submitted

    def resource_request_ids(
        self,
        fence: DuplexFence | None = None,
        *,
        submitted: bool | None = None,
    ) -> list[str]:
        return list(
            dict.fromkeys(
                resource.request_id
                for resource in self.request_resources.values()
                if (fence is None or resource.fence == fence) and (submitted is None or resource.submitted is submitted)
            )
        )

    def release_all_requests(self) -> list[str]:
        """Drop every reserved/submitted stage request; returns their ids for stage cleanup."""
        stale = self.resource_request_ids()
        self.request_resources.clear()
        return stale

    # ---- append sequencing ----

    def prepare_append(self, fence: DuplexFence) -> DuplexAppendReservation:
        self._validate_fence(fence)
        same_epoch = fence.epoch == self.accepted_fence.epoch
        input_seq = self.input_seq if same_epoch else 0
        input_turn_seq = self.input_turn_seq if same_epoch else 0
        append_turn_key = self._append_turn_key if same_epoch else None
        turn_key = (fence.epoch, fence.turn_id, 0)
        turn_seq = input_turn_seq + 1 if turn_key == append_turn_key else 1
        return DuplexAppendReservation(
            fence=fence,
            base_fence=self.accepted_fence,
            base_input_seq=self.input_seq,
            base_input_turn_seq=self.input_turn_seq,
            base_append_turn_key=self._append_turn_key,
            update=DuplexInputAppend(
                seq=input_seq + 1,
                turn_seq=turn_seq,
                turn_id=fence.turn_id,
            ),
        )

    def commit_append(self, reservation: DuplexAppendReservation) -> DuplexInputAppend:
        if (
            self.accepted_fence != reservation.base_fence
            or self.input_seq != reservation.base_input_seq
            or self.input_turn_seq != reservation.base_input_turn_seq
            or self._append_turn_key != reservation.base_append_turn_key
        ):
            raise RuntimeError("duplex append reservation is stale")
        self.accept_fence(reservation.fence)
        self.input_seq = reservation.update.seq
        self.input_turn_seq = reservation.update.turn_seq
        self._append_turn_key = (reservation.fence.epoch, reservation.fence.turn_id, 0)
        return reservation.update

    # ---- cancel / close of stage resources ----

    def release_fence(self, fence: DuplexFence) -> list[str]:
        stale = self.resource_request_ids(fence)
        self.request_resources = {
            resource_key: resource
            for resource_key, resource in self.request_resources.items()
            if resource.fence != fence
        }
        return stale

    def release_resources_for_request_ids(self, request_ids: Iterable[str]) -> list[str]:
        """Drop bindings for these request ids, whichever fence they sit on.

        Fence-scoped cancellation only releases the fence being cancelled.
        Overlapped draining output stages belong to an older turn fence and
        would otherwise stay until the session closes.
        """
        wanted = {request_id for request_id in request_ids if isinstance(request_id, str) and request_id}
        if not wanted:
            return []

        released = list(
            dict.fromkeys(
                resource.request_id for resource in self.request_resources.values() if resource.request_id in wanted
            )
        )
        self.request_resources = {
            resource_key: resource
            for resource_key, resource in self.request_resources.items()
            if resource.request_id not in wanted
        }
        return released

    def prepare_cancel_fence(
        self,
        cancelled_fence: DuplexFence,
        next_fence: DuplexFence,
    ) -> list[str]:
        """Advance the cancellation fence without dropping cleanup records."""
        current = self.accepted_fence
        if cancelled_fence.session_id != self.session_id:
            raise DuplexFenceMismatchError(current, cancelled_fence)
        if next_fence.session_id != self.session_id or next_fence.epoch <= cancelled_fence.epoch:
            raise DuplexFenceMismatchError(cancelled_fence, next_fence)
        current_key = (current.epoch, current.turn_id)
        cancelled_key = (cancelled_fence.epoch, cancelled_fence.turn_id)
        next_key = (next_fence.epoch, next_fence.turn_id)
        if cancelled_key > current_key:
            raise DuplexFenceMismatchError(current, cancelled_fence)
        if next_key > current_key:
            self.accept_fence(next_fence)
        return self.resource_request_ids(cancelled_fence)

    def begin_close(self, *, reason: str) -> bool:
        """Make close irreversible while retaining stage resources for cleanup retry."""
        self.accept_fence(self.fence)
        if self.lease.terminal_reason is not None:
            return True
        return self.lease.mark_terminal(reason)

    # ---- configuration ----

    @property
    def response_config(self) -> DuplexSessionConfig:
        """Return the immutable-for-this-lifecycle response configuration.

        ``config`` remains the session defaults.  A response takes a deep
        snapshot when it begins so response.create overrides and concurrent
        session updates cannot mutate each other's ownership domains.
        """
        return self._response.active_config or self.config

    @property
    def runtime_config(self) -> Mapping[str, object]:
        # Return a detached read-only top-level view. Nested dict/list values
        # are copied too; callers and plugins cannot mutate the session-owned
        # runtime configuration without going through replace_runtime_config().
        return MappingProxyType(_copy_runtime_value(self._runtime_config))  # type: ignore[arg-type]

    def replace_runtime_config(self, runtime_config: Mapping[str, object]) -> None:
        self._runtime_config = _copy_runtime_value(runtime_config)  # type: ignore[assignment]
        self._cached_sampling_params = None
        self.config_generation += 1

    @property
    def input_commit_seq(self) -> int:
        return self._input.commit_seq

    @property
    def history(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(message) for message in self._visible_history_messages())

    def _visible_history_messages(self) -> tuple[dict[str, object], ...]:
        placeholders = {id(message) for message in self._conversation.history_item_placeholders.values()}
        return tuple(message for message in self._conversation.messages if id(message) not in placeholders)

    def tool_history_anchor(self, request_id: str | None = None) -> tuple[int, int | None]:
        """Use the submitted history for calls from a snapshot-backed request."""
        if request_id is not None:
            for resource in self.request_resources.values():
                if resource.request_id == request_id and resource.tool_history_anchor is not None:
                    return resource.tool_history_anchor
        messages = self._visible_history_messages()
        return len(messages), self._history_source(messages[-1]).source_id if messages else None

    def history_source_ids(self) -> set[int]:
        """Return live source identities without copying message payloads."""
        return {item.source_id for item in self._conversation.sources.values()}

    def commit_response_tools(self, response_id: str, exchanges: tuple[DuplexToolExchange, ...]) -> None:
        """Version the stored answer with the tool steps that produced it."""
        answer = self._conversation.item_ids.get(f"item_{response_id}")
        if answer is None or answer.get("role") != "assistant":
            return
        source = self._history_source(answer)
        live = self.history_source_ids()
        tools = tuple(step for step in exchanges if step.source_id is None or step.source_id in live)
        if tools and tools != source.tool_exchanges:
            source.tool_exchanges = tools
            self._track_history_message(answer, changed=True)

    def history_for_prompt(self) -> tuple[tuple[dict[str, object], ...], tuple[str | None, ...]]:
        """Capture aligned prompt history/IDs, preserving nested media identity.

        Unlike ``history_snapshot``, only the top-level message dictionaries
        are copied. Callers must treat their shared nested contents as read-only.
        This runs synchronously on the owner loop, without yielding.
        """
        messages = self._visible_history_messages()
        item_ids = tuple(self._history_source(message).item_id for message in messages)
        return tuple(dict(message) for message in messages), item_ids

    @property
    def history_revision(self) -> int:
        return self._conversation.revision

    def history_snapshot(self) -> DuplexHistorySnapshot:
        """Capture content and identities together, without yielding ownership."""
        messages = self._visible_history_messages()
        sources = tuple(self._history_source(message) for message in messages)
        return DuplexHistorySnapshot(
            messages=tuple(copy_history_message(message) for message in messages),
            item_ids=tuple(source.item_id for source in sources),
            source_ids=tuple(source.source_id for source in sources),
            source_revisions=tuple(source.revision for source in sources),
            source_times_s=tuple(source.time_s for source in sources),
            tool_exchanges=tuple(source.tool_exchanges for source in sources),
            history_revision=self.history_revision,
        )

    @property
    def context_ledger(self) -> DuplexContextLedger:
        """Derived context nodes; they live and die with this session object."""
        return self._context_ledger

    def render_history_view(
        self, policy: DuplexContextViewPolicy, *, snapshot: DuplexHistorySnapshot | None = None
    ) -> DuplexHistoryView:
        """Render a stage's opt-in view from one snapshot; history is not modified."""
        if snapshot is None:
            snapshot = self.history_snapshot()
        return render_context_view(snapshot, self._context_ledger, policy)

    def _history_source(self, message: dict[str, object]) -> HistorySource:
        source = self._conversation.sources.get(id(message))
        if source is None or source.message is not message:
            raise RuntimeError("history_source_tracking_invariant")
        return source

    def _track_history_message(
        self, message: dict[str, object], *, item_id: str | None = None, changed: bool = False
    ) -> None:
        source = self._conversation.sources.get(id(message))
        if source is None:
            source = HistorySource(
                source_id=self._conversation.next_source_id,
                time_s=max(0.0, self._clock() - self.created_monotonic),
                message=message,
                item_id=item_id,
                hard_cutoff_ms=self._conversation.hard_truncations_ms.get(item_id) if item_id is not None else None,
            )
            self._conversation.next_source_id += 1
            self._conversation.sources[id(message)] = source
        else:
            source = self._history_source(message)
            if item_id is not None and source.item_id != item_id:
                source.item_id = item_id
                source.hard_cutoff_ms = self._conversation.hard_truncations_ms.get(item_id)
                changed = True
            if not changed:
                return
            if message.get("role") != "assistant":
                source.tool_exchanges = ()
            source.revision += 1
        if message.get("role") != "user":
            self._conversation.unanswered_user_source_ids.discard(source.source_id)
        self._conversation.revision += 1

    def _forget_history_message(self, message: dict[str, object]) -> None:
        if id(message) in self._conversation.sources:
            source = self._history_source(message)
            self._conversation.unanswered_user_source_ids.discard(source.source_id)
            del self._conversation.sources[id(message)]
            self._conversation.revision += 1
            for owner in self._conversation.sources.values():
                if owner.tool_exchanges:
                    kept = tuple(step for step in owner.tool_exchanges if step.source_id != source.source_id)
                    if len(kept) != len(owner.tool_exchanges):
                        owner.tool_exchanges = kept
                        self._track_history_message(owner.message, changed=True)

    def _history_item_metadata_changed(self, item_id: str) -> None:
        message = self._conversation.item_ids.get(item_id)
        if message is not None:
            self._track_history_message(message, changed=True)

    def _set_heard_prefix(self, item_id: str, prefix: tuple[str, int, int]) -> None:
        if self._conversation.heard_prefixes.get(item_id) != prefix:
            self._conversation.heard_prefixes[item_id] = prefix
            self._history_item_metadata_changed(item_id)

    def _record_history_hard_cutoff(self, item_id: str, cutoff_ms: int) -> None:
        message = self._conversation.item_ids.get(item_id)
        if message is None:
            return
        source = self._history_source(message)
        if source.hard_cutoff_ms is None or cutoff_ms < source.hard_cutoff_ms:
            source.hard_cutoff_ms = cutoff_ms
            self._track_history_message(message, changed=True)

    @property
    def active_request_id(self) -> str | None:
        return self._response.active_request_id

    @property
    def active_response_id(self) -> str | None:
        return self._response.active_response_id

    @property
    def active_response_turn_id(self) -> int | None:
        return self._response.active_response_turn_id

    @property
    def last_response_id(self) -> str | None:
        return self._response.last_response_id

    @property
    def last_response_turn_id(self) -> int | None:
        return self._response.last_response_turn_id

    @property
    def playback_ack_received(self) -> bool:
        return self._playback.ack_received

    @property
    def playback_rollback_cutoff_ms(self) -> int | None:
        """The latest response's hard playback limit, retained until its resident interruption."""
        return self._playback.rollback_cutoff_ms

    @property
    def overlap_speech_ms(self) -> int:
        return self._input.overlap_speech_ms

    @property
    def assistant_text_buffer(self) -> tuple[str, ...]:
        return tuple(self._response.assistant_text_buffer)

    @property
    def assistant_audio_text_marks(self) -> tuple[DuplexAssistantAudioTextMark, ...]:
        return tuple(self._response.assistant_audio_text_marks)

    def has_audio_only_response(self, response_id: str) -> bool:
        # A draining snapshot can still receive text after its first audio ACK.
        if self.response_has_draining_request(response_id):
            return False
        snapshot = self._conversation.assistant_response_snapshots.get(response_id)
        return snapshot is not None and snapshot[0].get("content") == ""

    def has_assistant_response_item(self, response_id: str, item_id: str) -> bool:
        if item_id != f"item_{response_id}":
            return False
        if self.active_response_id == response_id:
            return True
        message = self._conversation.item_ids.get(item_id) or self._conversation.pending_item_ids.get(item_id)
        if isinstance(message, dict) and message.get("role") == "assistant":
            return True
        return response_id in self._conversation.assistant_response_snapshots

    def playback_ack_is_too_late(self, response_id: str, item_id: str) -> bool:
        # An earlier ACK reserved this item's exact history position.  Later
        # ACKs update that slot in place, so they cannot append an old
        # assistant turn after a newer user input.
        if item_id in self._conversation.item_ids or item_id in self._conversation.history_item_placeholders:
            return False
        snapshot = self._conversation.assistant_response_snapshots.get(response_id)
        input_commit_seq = snapshot[2] if snapshot is not None else None
        if input_commit_seq is None and self.active_response_id == response_id:
            input_commit_seq = self._response.active_response_input_commit_seq
        return input_commit_seq is not None and self.input_commit_seq > input_commit_seq

    def reserve_history_item(self, item_id: str) -> None:
        """Reserve the current history position for a response-owned item."""
        if item_id in self._conversation.item_ids or item_id in self._conversation.history_item_placeholders:
            return
        placeholder: dict[str, object] = {}
        self._conversation.history_item_placeholders[item_id] = placeholder
        self._conversation.messages.append(placeholder)

    def _store_history_item_message(
        self,
        item_id: str,
        message: dict[str, object],
    ) -> dict[str, object]:
        """Materialize or update a response item without changing its order."""
        existing = self._conversation.item_ids.get(item_id)
        if existing is not None:
            changed = existing != message
            if existing is not message:
                existing.clear()
                existing.update(message)
            self._track_history_message(existing, changed=changed)
            return existing

        placeholder = self._conversation.history_item_placeholders.pop(item_id, None)
        if placeholder is not None:
            messages = self._conversation.messages
            # A response reserves its slot when it opens, so search from the newest message.
            for index in range(len(messages) - 1, -1, -1):
                if messages[index] is placeholder:
                    messages[index] = message
                    break
            else:
                messages.append(message)
        elif not any(candidate is message for candidate in self._conversation.messages):
            self._conversation.messages.append(message)
        self._conversation.item_ids[item_id] = message
        self._track_history_message(message, item_id=item_id)
        return message

    def _discard_history_item_placeholder(self, item_id: str) -> bool:
        placeholder = self._conversation.history_item_placeholders.pop(item_id, None)
        if placeholder is None:
            return False
        self._conversation.messages = [
            candidate for candidate in self._conversation.messages if candidate is not placeholder
        ]
        return True

    def release_response_history_snapshot(self, response_id: str | None, *, retain_heard_prefix: bool = False) -> None:
        """Release a final response snapshot after its playback fully commits."""
        if response_id is None or response_id == self.active_response_id:
            return
        self._conversation.assistant_response_snapshots.pop(response_id, None)
        item_id = f"item_{response_id}"
        # An audio-only response may have registered an empty pending item.
        # Its full ACK has no text to materialize, but still releases that state.
        self._conversation.pending_item_ids.pop(item_id, None)
        self._conversation.pending_truncations_ms.pop(item_id, None)
        self._conversation.hard_truncations_ms.pop(item_id, None)
        if not retain_heard_prefix:
            self._conversation.heard_prefixes.pop(item_id, None)
        self._discard_history_item_placeholder(item_id)

    def retire_history_calibration(self, response_id: str) -> None:
        """Release retired evidence while keeping the committed turn immutable.

        Only the stored prefix and its evidence cutoff survive with the history
        item. Without the original recording, an earlier truncate must clear
        that prefix rather than estimate a new alignment or restore full text.
        """
        if response_id == self.active_response_id or self.response_has_draining_request(response_id):
            return
        item_id = f"item_{response_id}"
        if (
            response_id not in self._conversation.assistant_response_snapshots
            and item_id not in self._conversation.hard_truncations_ms
        ):
            return
        prefix = self._conversation.heard_prefixes.get(item_id)
        cutoff = prefix[2] if prefix is not None else self.history_audio_cutoff(response_id)
        message = self._conversation.item_ids.get(item_id)
        if message is None and item_id in self._conversation.history_item_placeholders:
            message = self._store_history_item_message(item_id, _object_dict(role="assistant", content=""))
        retired_prefix: tuple[str, int, int] | None = None
        if message is not None and isinstance(content := message.get("content"), str):
            # Share the stored string; do not retain the original full reply.
            retired_prefix = (content, len(content), cutoff)
        # Keep the accepted evidence through cleanup so an identical retired
        # prefix remains a revision no-op when compared by _set_heard_prefix.
        self.release_response_history_snapshot(response_id, retain_heard_prefix=retired_prefix is not None)
        self.release_response_playback(response_id)
        self._conversation.item_audio_text_marks.pop(item_id, None)
        if retired_prefix is not None:
            self._set_heard_prefix(item_id, retired_prefix)

    def history_calibration_retired(self, response_id: str) -> bool:
        return (
            f"item_{response_id}" in self._conversation.heard_prefixes
            and response_id not in self._conversation.assistant_response_snapshots
        )

    @property
    def playback(self) -> DuplexPlaybackView:
        return self._playback.current.snapshot()

    @property
    def history_item_ids(self) -> Mapping[str, dict[str, object]]:
        return MappingProxyType({key: dict(value) for key, value in self._conversation.item_ids.items()})

    @property
    def pending_history_item_ids(self) -> Mapping[str, dict[str, object]]:
        return MappingProxyType({key: dict(value) for key, value in self._conversation.pending_item_ids.items()})

    def replace_config(self, config: DuplexSessionConfig) -> None:
        previous_seed = self.config.initial_user_text
        self.config = config
        self._cached_sampling_params = None
        self.config_generation += 1
        self.config_revision += 1
        if config.initial_user_text and config.initial_user_text != previous_seed:
            self.notify_new_user_item()

    def restore_config(self, previous: DuplexSessionConfig) -> None:
        """Undo a ``replace_config`` whose candidate never finished adopting.

        The forward replace already assigned the candidate, bumped
        ``config_generation``, and may have counted its seed text. Putting the
        previous object back through ``replace_config`` would count that seed
        again and advance the generation a second time.
        """
        candidate = self.config
        if (
            candidate.initial_user_text
            and candidate.initial_user_text != previous.initial_user_text
            and self._conversation.unbound_user_items > 0
        ):
            self._conversation.unbound_user_items -= 1
        self.config = previous
        self._cached_sampling_params = None
        if self.config_generation > 0:
            self.config_generation -= 1
        if self.config_revision > 0:
            self.config_revision -= 1

    def transition_turn(self, state: DuplexTurnState) -> None:
        self.turn_state = state

    def transition_session(self, state: DuplexSessionState) -> None:
        self.state = state

    def bind_request(self, request_id: str | None) -> None:
        self._response.active_request_id = request_id

    def clear_request(self, expected_request_id: str | None = None) -> bool:
        if expected_request_id is not None and self._response.active_request_id != expected_request_id:
            return False
        self._response.active_request_id = None
        return True

    def bind_response_turn(self, turn_id: int | None) -> None:
        self._response.active_response_turn_id = turn_id
        if turn_id is not None:
            self._response.last_response_turn_id = turn_id

    def active_response_accepts_model_turn(self, turn_id: int | None) -> bool:
        if self._response.active_response_id is None:
            return False
        if turn_id is None:
            return True
        # Overlapped input opens a new response_id per released turn; each
        # response only accepts its own turn. Draining prior TTS is keyed by
        # request_id → response_id, not by this guard.
        active_turn_id = self._response.active_response_turn_id
        if active_turn_id is None or int(turn_id) == int(active_turn_id):
            return True
        return False

    def bind_draining_request(self, request_id: str, response_id: str) -> None:
        """Map a still-playing draining-stage request onto the response that owns it."""
        if request_id and response_id:
            self._response.draining_response_by_request[request_id] = response_id

    def response_id_for_request(self, request_id: str | None) -> str | None:
        if isinstance(request_id, str) and request_id in self._response.draining_response_by_request:
            return self._response.draining_response_by_request[request_id]
        return self._response.active_response_id

    def pop_draining_request(self, request_id: str | None) -> str | None:
        if not isinstance(request_id, str):
            return None
        return self._response.draining_response_by_request.pop(request_id, None)

    def is_draining_request(self, request_id: str | None) -> bool:
        return isinstance(request_id, str) and request_id in self._response.draining_response_by_request

    def response_has_draining_request(self, response_id: str | None) -> bool:
        if response_id is None:
            return False
        return any(resp == response_id for resp in self._response.draining_response_by_request.values())

    def draining_request_ids(self) -> list[str]:
        """Request ids whose TTS is still running under a previous response."""
        return list(self._response.draining_response_by_request)

    def clear_draining_requests(self) -> None:
        self._response.draining_response_by_request.clear()

    def clear_draining_for_response(self, response_id: str | None) -> None:
        """Drop draining bindings owned by ``response_id``; leave other responses intact."""
        if response_id is None:
            return
        self._response.draining_response_by_request = {
            rid: resp for rid, resp in self._response.draining_response_by_request.items() if resp != response_id
        }

    def append_history_message(self, message: dict[str, object]) -> None:
        self._conversation.messages.append(message)
        self._track_history_message(message)

    def notify_new_user_item(self, message: dict[str, object] | None = None) -> None:
        """Mark an owned user message or an unbound seed ready for a response."""
        self._conversation.user_turn_seq += 1
        if message is None:
            self._conversation.unbound_user_items += 1
        else:
            self._conversation.unanswered_user_source_ids.add(self._history_source(message).source_id)

    def user_source_ids_for_items(self, item_ids: Iterable[str]) -> tuple[int, ...]:
        """Resolve current user item identities without copying a history snapshot."""
        return tuple(
            self._history_source(message).source_id
            for item_id in item_ids
            if (message := self._conversation.item_ids.get(item_id)) is not None and message.get("role") == "user"
        )

    def pending_user_source_ids(self) -> tuple[int, ...]:
        """Capture exact input eligibility before an asynchronous response attempt."""
        return tuple(sorted(self._conversation.unanswered_user_source_ids))

    def restore_unanswered_user_sources(self, source_ids: tuple[int, ...]) -> None:
        """Rearm still-effective rejected input without consuming new arrivals.

        Corrections/transcripts keep the source identity; deletion/recreation
        removes it. Repeated compensation is idempotent.
        """
        live = {
            self._history_source(message).source_id
            for message in self._visible_history_messages()
            if message.get("role") == "user"
        }
        pending = self._conversation.unanswered_user_source_ids
        pending.intersection_update(live)
        pending.update(source_id for source_id in source_ids if source_id in live)

    def user_turn_seq(self) -> int:
        """How many user turns have entered this session."""
        return self._conversation.user_turn_seq

    def unanswered_user_items(self) -> int:
        """Count unbound seeds and effective user sources awaiting a response."""
        return self._conversation.unbound_user_items + len(self._conversation.unanswered_user_source_ids)

    def reset_unanswered_user_items(self) -> None:
        """A turn has started: the pending items are now its input."""
        self._conversation.unbound_user_items = 0
        self._conversation.unanswered_user_source_ids.clear()

    @property
    def pending_input_bytes(self) -> int:
        return self._input.reserved_input_bytes + self._input.queued_input_bytes

    @property
    def pending_input_turns(self) -> int:
        return self._input.pending_turns

    def reserve_input_bytes(self, size: int, *, limit: int, queued: bool = False) -> bool:
        size = max(0, int(size))
        if self.pending_input_bytes + size > int(limit):
            return False
        if queued:
            self._input.queued_input_bytes += size
        else:
            self._input.reserved_input_bytes += size
        return True

    def release_input_bytes(self, size: int, *, queued: bool = False) -> None:
        size = max(0, int(size))
        if queued:
            self._input.queued_input_bytes = max(0, self._input.queued_input_bytes - size)
        else:
            self._input.reserved_input_bytes = max(0, self._input.reserved_input_bytes - size)

    def release_buffered_input_bytes(self) -> None:
        # Buffered audio can be discarded without releasing later mailbox appends.
        self._input.reserved_input_bytes = 0

    def reserve_pending_turn(self, *, limit: int) -> bool:
        if self._input.pending_turns >= int(limit):
            return False
        self._input.pending_turns += 1
        return True

    def release_pending_turn(self) -> None:
        self._input.pending_turns = max(0, self._input.pending_turns - 1)

    def mark_user_input_activity(self) -> None:
        self.turn_state = DuplexTurnState.USER_SPEAKING

    def cancel_pending_input(self) -> dict[str, int]:
        """Drop processed input reservations, not appends still queued in the mailbox."""
        cancelled = {"text_chunks": 0, "audio_chunks": 0}
        self.release_buffered_input_bytes()
        self.turn_state = DuplexTurnState.IDLE
        return cancelled

    def commit_audio_input(
        self,
        *,
        transcript: str | None = None,
        turn_id: int | None = None,
    ) -> DuplexCommittedInput:
        input_audio_part: dict[str, object] = {
            "type": "audio_url",
            "audio_url": {"url": "native-duplex:input-audio"},
        }
        if transcript:
            input_audio_part["transcript"] = transcript
        text_slot = (
            self._conversation.history_item_placeholders.get(f"item_{self.active_response_id}")
            if not self.capabilities.emits_audio and self._response.active_response_awaits_input_commit
            else None
        )
        self._bind_active_response_to_input_commit(self._input.commit_seq + 1)
        self._input.commit_seq += 1
        message = _object_dict(role="user", content=[input_audio_part])
        if transcript:
            message["transcript"] = transcript
        messages = self._conversation.messages
        # The slot was reserved when the response opened, so search from the newest message.
        index = (
            next((i for i in range(len(messages) - 1, -1, -1) if messages[i] is text_slot), None)
            if text_slot is not None
            else None
        )
        if index is None:
            self.append_history_message(message)
        else:
            # This is the input that opened the response, not a later user turn.
            self._conversation.messages.insert(index, message)
            self._track_history_message(message)
        self._conversation.user_turn_seq += 1
        self.turn_state = DuplexTurnState.USER_COMMITTED
        return DuplexCommittedInput(
            message=message,
            turn_id=self.turn_id if turn_id is None else int(turn_id),
            epoch=self.epoch,
            input_commit_seq=self._input.commit_seq,
        )

    def input_audio_part(self, item_id: str) -> dict[str, object] | None:
        """Return the native audio part whose identity owns this item's ASR."""
        message = self._conversation.item_ids.get(item_id)
        if message is None or message.get("role") != "user":
            return None
        content = message.get("content")
        if not isinstance(content, list):
            return None
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "audio_url"
                and part.get("audio_url") == {"url": "native-duplex:input-audio"}
            ):
                return part
        return None

    def update_input_transcript(
        self,
        item_id: str,
        transcript: str,
        *,
        audio_part: dict[str, object] | None,
    ) -> bool:
        """Attach ASR text only to the audio part captured for this request.

        Public item IDs can be deleted and reused. A fresh native placeholder
        has the same value, but must not receive the old audio's transcript.
        """
        if audio_part is None or self.input_audio_part(item_id) is not audio_part:
            return False
        message = self._conversation.item_ids[item_id]
        if "transcript" in message or "transcript" in audio_part:
            return False
        audio_part["transcript"] = transcript
        message["transcript"] = transcript
        self._track_history_message(message, changed=True)
        return True

    def complete_model_turn(self, turn_id: int, *, advance_input_fence: bool = True) -> None:
        """Advance the model-owned output identity after its terminal signal."""
        completed_turn_id = int(turn_id)
        self._response.request_started_at_s_by_turn = {
            pending_turn_id: started_at_s
            for pending_turn_id, started_at_s in self._response.request_started_at_s_by_turn.items()
            if pending_turn_id > completed_turn_id
        }
        self._response.ttft_ms_by_turn = {
            pending_turn_id: ttft_ms
            for pending_turn_id, ttft_ms in self._response.ttft_ms_by_turn.items()
            if pending_turn_id > completed_turn_id
        }
        self._response.ttft_origin_by_turn = {
            pending_turn_id: origin
            for pending_turn_id, origin in self._response.ttft_origin_by_turn.items()
            if pending_turn_id > completed_turn_id
        }
        if completed_turn_id >= self.turn_id:
            self.turn_id = completed_turn_id + 1
            if advance_input_fence:
                self.sync_fence()
        if self.perf is not None:
            self.perf.close_turns(epoch=self.epoch, up_to_turn_id=completed_turn_id)

    def _bind_active_response_to_input_commit(self, input_commit_seq: int) -> None:
        if self.active_response_id is not None and self._response.active_response_awaits_input_commit:
            self._response.active_response_input_commit_seq = int(input_commit_seq)
            self._response.active_response_awaits_input_commit = False

    def reserve_response_options(self, options: ResponseCreateOptions) -> None:
        candidate = copy.copy(self.config)
        candidate.extra_body = dict(self.config.extra_body)
        options.apply_to(candidate)
        candidate.with_output_capabilities(self.capabilities)
        if self._response.active_response_id is not None:
            raise RuntimeError("response options cannot be reserved while a response is active")
        if self._response.pending_options is not None:
            raise RuntimeError("response options are already reserved")
        self._response.pending_options = options

    def discard_response_options(self) -> None:
        self._response.pending_options = None

    def _activate_response_options(self) -> None:
        options = self._response.pending_options
        self._response.active_config = copy.deepcopy(self.config)
        self._response.pending_options = None
        if options is not None:
            options.apply_to(self._response.active_config)

    def _restore_response_config(self) -> None:
        self._response.active_config = None
        self._response.pending_options = None

    def snapshot_active_response_for_drain(self) -> None:
        """Keep the active response ACK-admissible after a later response starts.

        Overlapped commit calls ``begin_response`` while prior TTS is still
        draining. That clears the live text buffer and playback cursor.
        ``end_response`` is the normal snapshot, but it would also close the
        response. Copy the same snapshot (and reserve the history slot) first
        so a playback ACK for the draining response is not
        ``playback_item_not_found``.
        """
        response_id = self.active_response_id
        if response_id is None:
            return
        if response_id not in self._playback.by_response:
            self._playback.by_response[response_id] = self._playback.current
        assistant_text = "".join(self._response.assistant_text_buffer).strip()
        message = _object_dict(role="assistant", content=assistant_text)
        seq = self._response.active_response_input_commit_seq
        if seq is None:
            seq = self.input_commit_seq
        self._conversation.assistant_response_snapshots[response_id] = (
            copy.deepcopy(message),
            tuple(copy.deepcopy(self._response.assistant_audio_text_marks)),
            seq,
        )
        self.reserve_history_item(f"item_{response_id}")

    def append_draining_assistant_text(self, response_id: str, text: str) -> None:
        """Append text onto a snapshotted draining response, not the active one."""
        if not text:
            return
        snapshot = self._conversation.assistant_response_snapshots.get(response_id)
        if snapshot is None:
            return
        message, marks, seq = snapshot
        content = message.get("content")
        if not isinstance(content, str):
            content = ""
        message["content"] = content + text
        self._conversation.assistant_response_snapshots[response_id] = (message, marks, seq)

    def assistant_transcript(self, response_id: str | None = None) -> str:
        """Joined assistant text for the active response, or a draining snapshot."""
        if response_id is not None and response_id != self.active_response_id:
            snapshot = self._conversation.assistant_response_snapshots.get(response_id)
            if snapshot is None:
                return ""
            content = snapshot[0].get("content")
            return content if isinstance(content, str) else ""
        return "".join(self._response.assistant_text_buffer)

    def begin_response(self, *, turn_id: int | None = None) -> str:
        if self._response_aggregator is not None:
            self._log_response_aggregator()
        self._activate_response_options()
        response_id = f"resp-{self.session_id}-{self.epoch}-{uuid4().hex[:8]}"
        self._response.active_response_id = response_id
        self._response.active_response_turn_id = self.turn_id if turn_id is None else int(turn_id)
        pending_ttft_ms = self._response.ttft_ms_by_turn.pop(self._response.active_response_turn_id, None)
        pending_ttft_origin = self._response.ttft_origin_by_turn.pop(self._response.active_response_turn_id, None)
        self._response.last_response_turn_id = self._response.active_response_turn_id
        self._clear_response_request_timing()
        self._response.active_response_request_started_at_s = self._response.request_started_at_s_by_turn.pop(
            self._response.active_response_turn_id,
            None,
        )
        if pending_ttft_ms is not None:
            self._response.active_response_ttft_ms = pending_ttft_ms
            self._response.active_response_ttft_origin = pending_ttft_origin or PRE_PROTOCOL_FIRST_TEXT_TTFT_ORIGIN
        self._response.active_response_input_commit_seq = self.input_commit_seq
        self._response.active_response_awaits_input_commit = self.turn_state == DuplexTurnState.USER_SPEAKING
        self._response.last_response_id = response_id
        self._response.assistant_text_buffer.clear()
        self._response.assistant_audio_text_marks.clear()
        self._clear_response_metrics()
        self._playback.rollback_cutoff_ms = None
        self._playback.current = DuplexPlaybackCursor()
        self._playback.by_response[response_id] = self._playback.current
        self.turn_state = DuplexTurnState.ASSISTANT_GENERATING
        self._start_response_aggregator()
        if self.perf is not None:
            self.perf.bind_response(
                epoch=self.epoch, turn_id=self._response.active_response_turn_id, response_id=response_id
            )
        if not self.capabilities.emits_audio:
            # Input may continue while text is emitted. Reserve its position
            # before a later user commit, without waiting for playback.
            self.reserve_history_item(f"item_{response_id}")
        if self.actions is not None:
            self.capture_response_count += 1
            self.capture_listening_scope_open = False
            try:
                # Binding the response seals the listening scope; make retention
                # room first. A re-bind of the same response seals nothing.
                if self.actions.open_scope_response_id != response_id:
                    self.ensure_capture_retention_room()
                self.actions.bind_response(
                    response_id,
                    epoch=self.epoch,
                    turn_id=self._response.active_response_turn_id,
                    response_index=self.capture_response_count,
                )
            except ActionLedgerError as exc:
                self._defer_capture_failure(exc)
        return response_id

    def capture_scope_index(self) -> int:
        """The capture envelope's scope index of an append submitted now, capture on only.

        A response's appends carry its bind count. The appends submitted while no
        response is bound belong to one listening scope, from the first of them
        until a response binds or the epoch advances; they carry ``-(scope + 1)``
        for the session's ``scope``-th listening scope, so no two scopes of a
        session share a derived seed. The first of them opens the scope in the
        ledger, so a bind that precedes its payload seals it with its index.
        """
        if self.active_response_id is not None:
            return self.capture_response_count
        if not self.capture_listening_scope_open:
            self.capture_listening_scope_count += 1
            self.capture_listening_scope_open = True
            if self.actions is not None:
                self.actions.open_listening_scope(
                    -self.capture_listening_scope_count, epoch=self.epoch, turn_id=self.turn_id
                )
        return -self.capture_listening_scope_count

    def pop_ended_response_stage_metrics(self, response_id: object) -> dict[str, dict[str, object]] | None:
        if not isinstance(response_id, str):
            return None
        return self._ended_response_stage_metrics.pop(response_id, None)

    def _clear_response_metrics(self) -> None:
        self._response.stage_metrics.clear()
        self._response.stage_metric_tpot_weighted_ms.clear()
        self._response.stage_metric_tpot_weight.clear()
        self._response.stage_metric_interval_sums.clear()

    def _response_aggregator_wall_start_ts(self) -> float:
        now_wall_s = time.time()
        started_at_s = self._response.active_response_request_started_at_s
        if started_at_s is None:
            return now_wall_s
        elapsed_s = max(0.0, self._clock() - started_at_s)
        return now_wall_s - elapsed_s

    def _new_response_aggregator(self) -> OrchestratorAggregator:
        num_stages = max(int(self.num_stages), 1)
        return OrchestratorAggregator(
            num_stages=num_stages,
            log_stats=True,
            wall_start_ts=self._response_aggregator_wall_start_ts(),
            final_stage_id_for_e2e=num_stages - 1,
            stage_table_exclude=DUPLEX_STAGE_TABLE_EXCLUDE,
        )

    def _start_response_aggregator(self) -> None:
        if not self.log_stats:
            self._pending_stage_request_stats.clear()
            return
        self._response_aggregator = self._new_response_aggregator()
        pending, self._pending_stage_request_stats = self._pending_stage_request_stats, []
        for stage_id, stats in pending:
            self._record_stage_request_stats(stage_id, stats)

    def _record_stage_request_stats(self, stage_id: int, metrics: StageRequestStats) -> None:
        aggregator = self._response_aggregator
        request_id = self.active_response_id
        if aggregator is None or request_id is None:
            return
        if stage_id < 0 or stage_id >= aggregator.num_stages:
            return
        aggregator.on_stage_metrics(stage_id, request_id, metrics, metrics.final_output_type)

    def observe_stage_request_stats(self, stage_id: int, metrics: StageRequestStats) -> None:
        """Feed one engine ``StageRequestStats`` into the response's logger table."""
        if not self.log_stats:
            return
        event = copy.copy(metrics)
        if event.stage_id is None:
            event.stage_id = stage_id
        if self.active_response_id is None:
            self._pending_stage_request_stats.append((int(stage_id), event))
            return
        if self._response_aggregator is None:
            self._start_response_aggregator()
        self._record_stage_request_stats(int(stage_id), event)

    def _log_response_aggregator(self) -> None:
        aggregator = self._response_aggregator
        self._response_aggregator = None
        self._pending_stage_request_stats.clear()
        if aggregator is None:
            return
        response_id = self._response.active_response_id
        if response_id is not None and str(response_id) not in aggregator.e2e_done:
            final_stage = aggregator.num_stages - 1 if aggregator.num_stages > 0 else 0
            aggregator.on_finalize_request(final_stage, response_id, aggregator.wall_start_ts)
        for rid, events in aggregator.stage_events.items():
            aggregator.stage_events[rid] = _one_row_per_stage(events)
        aggregator.build_and_log_summary()

    def _clear_response_request_timing(self) -> None:
        self._response.active_response_request_started_at_s = None
        self._response.active_response_ttft_ms = None
        self._response.active_response_ttfp_ms = None
        self._response.active_response_ttft_origin = None

    def mark_model_turn_request_started(self, turn_id: int, started_at_s: float) -> None:
        """Record the native request start that can own one model turn.

        Pending turns keep the latest accepted append. After ``begin_response``
        the first accepted append wins; later appends must not rebind.
        First pre-protocol text on a pending turn also freezes that origin so
        overlapping speech after the model has started generating does not
        move TTFT/TTFP.
        """
        turn_id = int(turn_id)
        started_at_s = float(started_at_s)
        if self.active_response_turn_id == turn_id:
            if self._response.active_response_request_started_at_s is None:
                self._response.active_response_request_started_at_s = started_at_s
            return
        if turn_id in self._response.ttft_ms_by_turn:
            return
        self._response.request_started_at_s_by_turn[turn_id] = started_at_s

    def mark_turn_first_text(
        self,
        turn_id: int | None,
        *,
        observed_at_s: float,
        origin: str | None = None,
    ) -> dict[str, object]:
        """Stamp TTFT from text that is not yet on the protocol wire.

        Plugins report the observation; this records it against the pending
        turn clock so ``begin_response`` can attach it without emitting a
        text delta. ``origin`` is the plugin's measurement label; omitted
        values use the generic pre-protocol origin.
        """
        resolved_origin = origin if isinstance(origin, str) and origin else PRE_PROTOCOL_FIRST_TEXT_TTFT_ORIGIN
        if turn_id is None:
            turn_id = self.active_response_turn_id
        if turn_id is None:
            turn_id = self.turn_id
        turn_id = int(turn_id)
        if self.active_response_turn_id == turn_id and self._response.active_response_request_started_at_s is not None:
            if self._response.active_response_ttft_ms is None:
                self._response.active_response_ttft_origin = resolved_origin
            return self.mark_response_first_outputs(
                observed_at_s=observed_at_s,
                has_text=True,
                has_audio=False,
            )
        if turn_id in self._response.ttft_ms_by_turn:
            return {}
        started_at_s = self._response.request_started_at_s_by_turn.get(turn_id)
        if started_at_s is None:
            return {}
        self._response.ttft_ms_by_turn[turn_id] = max(0.0, (float(observed_at_s) - started_at_s) * 1000.0)
        self._response.ttft_origin_by_turn[turn_id] = resolved_origin
        return {}

    def mark_response_first_outputs(
        self,
        *,
        observed_at_s: float,
        has_text: bool,
        has_audio: bool,
    ) -> dict[str, object]:
        """Return server-monotonic TTF metrics newly observed for the active response."""
        started_at_s = self._response.active_response_request_started_at_s
        if started_at_s is None:
            return {}
        elapsed_ms = max(0.0, (float(observed_at_s) - started_at_s) * 1000.0)
        newly_observed = False
        if has_text and self._response.active_response_ttft_ms is None:
            self._response.active_response_ttft_ms = elapsed_ms
            newly_observed = True
        if has_audio and self._response.active_response_ttfp_ms is None:
            self._response.active_response_ttfp_ms = elapsed_ms
            newly_observed = True
        if not newly_observed:
            return {}
        return self._response_request_metrics()

    def _response_request_metrics(self) -> dict[str, object]:
        origin = dict(RESPONSE_REQUEST_MEASUREMENT_ORIGIN)
        if self._response.active_response_ttft_origin:
            origin["ttft"] = self._response.active_response_ttft_origin
        metrics: dict[str, object] = {
            "source": "server_monotonic_request_start",
            "measurement_origin": origin,
        }
        if self._response.active_response_ttft_ms is not None:
            metrics["ttft_ms"] = self._response.active_response_ttft_ms
        if self._response.active_response_ttfp_ms is not None:
            metrics["ttfp_ms"] = self._response.active_response_ttfp_ms
        return metrics

    def stash_stage_metrics(self, stage_metrics: Mapping[Any, Any] | None) -> None:
        """Hold a stage snapshot until a response exists to attribute it to.

        A stage that hands its output to the next stage instead of the client
        (stage 0 feeding the TTS stage) reports its token metrics before the
        response carrying those tokens is created. Dropping them would leave
        every response without an engine-side token count; holding them keeps
        the count whole, at the cost of attributing a turn the model never
        spoke to the next response it does speak.
        """
        if not isinstance(stage_metrics, Mapping):
            return
        snapshot: dict[str, dict[str, object]] = {}
        for stage_id, values in stage_metrics.items():
            if isinstance(values, Mapping):
                snapshot[str(stage_id)] = {str(key): value for key, value in values.items()}
        if not snapshot:
            return
        if self.active_response_id is not None:
            self.add_response_stage_metrics(snapshot)
            return
        self._pending_stage_metrics.append(snapshot)

    def accumulate_response_stage_metrics(
        self,
        stage_metrics: Mapping[Any, Any] | None,
    ) -> dict[str, dict[str, object]]:
        self.add_response_stage_metrics(stage_metrics)
        return self.response_stage_metrics_snapshot()

    def response_stage_metrics_snapshot(self) -> dict[str, dict[str, object]]:
        return _copy_metric_value(self._response.stage_metrics)

    def add_response_stage_metrics(self, stage_metrics: Mapping[Any, Any] | None) -> None:
        """Fold a stage snapshot into the active response without copying the totals."""
        if self.active_response_id is None:
            return
        if self._pending_stage_metrics:
            pending, self._pending_stage_metrics = self._pending_stage_metrics, []
            for held in pending:
                self.add_response_stage_metrics(held)
        if not isinstance(stage_metrics, Mapping):
            return

        additive_fields = _STAGE_METRIC_ADDITIVE_FIELDS
        first_positive_fields = _STAGE_METRIC_FIRST_POSITIVE_FIELDS
        interval_fields = _STAGE_METRIC_INTERVAL_FIELDS
        handled_fields = _STAGE_METRIC_HANDLED_FIELDS

        for raw_stage_id, raw_values in stage_metrics.items():
            if not isinstance(raw_values, Mapping):
                continue
            stage_id = str(raw_stage_id)
            current = self._response.stage_metrics.setdefault(stage_id, {})
            for name in additive_fields:
                value = raw_values.get(name)
                if isinstance(value, int | float) and not isinstance(value, bool):
                    previous = current.get(name, 0)
                    addend = previous if isinstance(previous, int | float) and not isinstance(previous, bool) else 0
                    current[name] = addend + value
            for name in first_positive_fields:
                value = raw_values.get(name)
                current_value = current.get(name)
                if (
                    isinstance(value, int | float)
                    and not isinstance(value, bool)
                    and value > 0
                    and not (isinstance(current_value, int | float) and current_value > 0)
                ):
                    current[name] = value
            for list_name, mean_name in interval_fields:
                values = raw_values.get(list_name)
                if isinstance(values, list):
                    combined = current.get(list_name)
                    if not isinstance(combined, list):
                        combined = current[list_name] = []
                    added = [
                        value for value in values if isinstance(value, int | float) and not isinstance(value, bool)
                    ]
                    combined.extend(added)
                    # Keep a running sum so each update costs its own samples, not the whole reply.
                    key = (stage_id, list_name)
                    total = self._response.stage_metric_interval_sums.get(key, 0.0) + sum(added)
                    self._response.stage_metric_interval_sums[key] = total
                    current[mean_name] = total / len(combined) if combined else 0.0

            tpot_ms = raw_values.get("vllm_tpot_ms")
            token_count = raw_values.get("num_tokens_out")
            if isinstance(tpot_ms, int | float) and tpot_ms > 0:
                weight = _tpot_interval_weight(token_count)
                self._response.stage_metric_tpot_weighted_ms[stage_id] = (
                    self._response.stage_metric_tpot_weighted_ms.get(stage_id, 0.0) + float(tpot_ms) * weight
                )
                self._response.stage_metric_tpot_weight[stage_id] = (
                    self._response.stage_metric_tpot_weight.get(stage_id, 0) + weight
                )
                current["vllm_tpot_ms"] = self._response.stage_metric_tpot_weighted_ms[stage_id] / float(
                    self._response.stage_metric_tpot_weight[stage_id]
                )

            for name, value in raw_values.items():
                if name not in handled_fields:
                    vt = type(value)
                    current[str(name)] = (
                        value
                        if (value is None or vt is str or vt is int or vt is float or vt is bool or vt is bytes)
                        else _copy_metric_value(value)
                    )

    def accumulate_overlap_speech(self, duration_ms: int) -> int:
        self._input.overlap_speech_ms += max(0, int(duration_ms))
        return self._input.overlap_speech_ms

    def reset_overlap_speech(self) -> int:
        previous = self._input.overlap_speech_ms
        self._input.overlap_speech_ms = 0
        return previous

    def append_assistant_text(self, text: str) -> None:
        if text:
            self._response.assistant_text_buffer.append(text)

    def mark_audio_sent(
        self,
        duration_ms: int | None = None,
        *,
        text_chars: int | None = None,
        audio_text_marks: list[dict[str, object]] | None = None,
        text_requires_complete_audio: bool = False,
        audio_complete: bool = False,
        response_id: str | None = None,
    ) -> None:
        if response_id is not None and response_id != self.active_response_id:
            self._mark_draining_audio_sent(
                response_id,
                duration_ms,
                text_chars=text_chars,
                audio_text_marks=audio_text_marks,
                text_requires_complete_audio=text_requires_complete_audio,
                audio_complete=audio_complete,
            )
            return
        playback = self._playback.current
        playback.text_requires_complete_audio |= text_requires_complete_audio
        playback.audio_complete |= audio_complete
        if duration_ms is not None:
            playback.generated_ms = max(playback.generated_ms, duration_ms)
            playback.sent_ms = max(playback.sent_ms, duration_ms)
            if text_chars is not None and text_chars >= 0:
                self._response.assistant_audio_text_marks.append(
                    DuplexAssistantAudioTextMark(
                        text_chars=int(text_chars),
                        audio_end_ms=max(0, int(duration_ms)),
                    )
                )
        if audio_text_marks:
            for raw_mark in audio_text_marks:
                if not isinstance(raw_mark, dict):
                    continue
                raw_text_chars = raw_mark.get("text_chars")
                raw_audio_end_ms = raw_mark.get("audio_end_ms", raw_mark.get("audio_ms"))
                if not isinstance(raw_text_chars, int | float) or not isinstance(raw_audio_end_ms, int | float):
                    continue
                self._response.assistant_audio_text_marks.append(
                    DuplexAssistantAudioTextMark(
                        text_chars=max(0, int(raw_text_chars)),
                        audio_end_ms=max(0, int(raw_audio_end_ms)),
                    )
                )
        self.turn_state = DuplexTurnState.ASSISTANT_PLAYING

    def _mark_draining_audio_sent(
        self,
        response_id: str,
        duration_ms: int | None,
        *,
        text_chars: int | None,
        audio_text_marks: list[dict[str, object]] | None,
        text_requires_complete_audio: bool,
        audio_complete: bool,
    ) -> None:
        """Attribute audio to a draining response, not the newly active cursor."""
        playback = self._playback_cursor_for_response(response_id)
        playback.text_requires_complete_audio |= text_requires_complete_audio
        playback.audio_complete |= audio_complete
        marks: list[DuplexAssistantAudioTextMark] = []
        snapshot = self._conversation.assistant_response_snapshots.get(response_id)
        if snapshot is not None:
            marks = list(snapshot[1])
        if duration_ms is not None:
            playback.generated_ms = max(playback.generated_ms, duration_ms)
            playback.sent_ms = max(playback.sent_ms, duration_ms)
            if text_chars is not None and text_chars >= 0:
                marks.append(
                    DuplexAssistantAudioTextMark(
                        text_chars=int(text_chars),
                        audio_end_ms=max(0, int(duration_ms)),
                    )
                )
        if audio_text_marks:
            for raw_mark in audio_text_marks:
                if not isinstance(raw_mark, dict):
                    continue
                raw_text_chars = raw_mark.get("text_chars")
                raw_audio_end_ms = raw_mark.get("audio_end_ms", raw_mark.get("audio_ms"))
                if not isinstance(raw_text_chars, int | float) or not isinstance(raw_audio_end_ms, int | float):
                    continue
                marks.append(
                    DuplexAssistantAudioTextMark(
                        text_chars=max(0, int(raw_text_chars)),
                        audio_end_ms=max(0, int(raw_audio_end_ms)),
                    )
                )
        if snapshot is not None:
            message, _, seq = snapshot
            self._conversation.assistant_response_snapshots[response_id] = (message, tuple(marks), seq)

    def _playback_cursor_for_response(self, response_id: str | None = None) -> DuplexPlaybackCursor:
        if response_id is None:
            return self._playback.current
        playback = self._playback.by_response.get(response_id)
        if playback is None:
            # A restored or legacy session may not have response-scoped state.
            # Keep its acknowledgement isolated from the active response.
            playback = DuplexPlaybackCursor()
            self._playback.by_response[response_id] = playback
        return playback

    def playback_for_response(self, response_id: str | None = None) -> DuplexPlaybackView:
        # Reading late cancellation/output metadata must not recreate a retired
        # cursor. Only generation and validated ACKs may allocate one.
        if response_id is None:
            return self._playback.current.snapshot()
        playback = self._playback.by_response.get(response_id)
        return playback.snapshot() if playback is not None else DuplexPlaybackCursor().snapshot()

    def acknowledge_playback(
        self,
        played_ms: int,
        committed_ms: int | None = None,
        *,
        response_id: str | None = None,
    ) -> DuplexPlaybackView:
        self._playback.ack_received = True
        playback = self._playback_cursor_for_response(response_id)
        playback.acknowledge(played_ms, committed_ms)
        return playback.snapshot()

    def truncate_playback_commit(
        self,
        committed_ms: int,
        *,
        response_id: str | None = None,
    ) -> DuplexPlaybackView:
        playback = self._playback_cursor_for_response(response_id)
        playback.truncate_committed(committed_ms)
        if response_id == self.last_response_id and self.last_response_turn_id is not None:
            prior = self._playback.rollback_cutoff_ms
            cutoff = playback.committed_ms if playback.sent_ms or playback.generated_ms else max(0, int(committed_ms))
            self._playback.rollback_cutoff_ms = cutoff if prior is None else min(prior, cutoff)
        return playback.snapshot()

    def release_response_playback(self, response_id: str | None) -> None:
        if response_id is None or response_id == self.active_response_id:
            return
        playback = self._playback.by_response.pop(response_id, None)
        item_id = f"item_{response_id}"
        if (
            playback is not None
            and max(playback.sent_ms, playback.generated_ms) > 0
            and item_id in self._conversation.item_ids
        ):
            self._conversation.retired_audio_item_ids.add(item_id)

    def release_zero_audio_response(self, response_id: str | None) -> None:
        """Release a reply that produced no audio; it never receives a playback ACK."""
        if response_id is None:
            return
        playback = self._playback.by_response.get(response_id)
        if playback is not None and max(playback.sent_ms, playback.generated_ms) == 0:
            self.release_response_history_snapshot(response_id)
            self.release_response_playback(response_id)

    def history_item_has_audio(self, item_id: str) -> bool:
        """Whether this item's response produced audio, including after cleanup.

        A transcript or an empty cursor does not establish audio ownership.
        Retired provenance follows the stored item's lifetime, not an ACK's.
        """
        playback = self._playback_cursor_for_item_id(item_id)
        return item_id in self._conversation.retired_audio_item_ids or (
            playback is not None and max(playback.sent_ms, playback.generated_ms) > 0
        )

    def finalize_response_playback(self, response_id: str | None, *, require_audio_complete: bool = False) -> bool:
        """Reconcile history and release finished, acknowledged or truncated output.

        ACK and output completion may arrive in either order. Both paths use
        this check; neither requires another client ACK to finish cleanup.
        Calibration retains incomplete evidence in its bounded cache.
        Returns whether answer text was committed, for plugin settlement.
        """
        if (
            response_id is None
            or response_id == self.active_response_id
            or self.response_has_draining_request(response_id)
        ):
            return False
        if self.history_calibration_retired(response_id):
            self.release_response_playback(response_id)
            return False
        playback = self._playback.by_response.get(response_id)
        snapshot = self._conversation.assistant_response_snapshots.get(response_id)
        committed_history = False
        item_id = f"item_{response_id}"
        hard_truncated = item_id in self._conversation.hard_truncations_ms
        if hard_truncated and playback is self._playback.current:
            # Playback stopped even if calibration retains the response cursor.
            # Detach only this reply's gate; a newer reply keeps its own cursor.
            self._playback.current = DuplexPlaybackCursor()
        if playback is not None:
            total_ms = max(playback.sent_ms, playback.generated_ms)
            if self.has_assistant_response_item(response_id, item_id):
                if require_audio_complete and total_ms > 0 and snapshot is not None and snapshot[0].get("content"):
                    # Calibration still needs the original reply after a stop,
                    # including its hard cutoff. Its cache owns bounded retirement.
                    if not playback.audio_complete or self.history_audio_cutoff(response_id) < total_ms:
                        return False
                elif not hard_truncated and playback.committed_ms < total_ms:
                    return False
            if snapshot is not None and total_ms > 0 and not self.playback_ack_is_too_late(response_id, item_id):
                if self.has_audio_only_response(response_id):
                    self.register_history_item(item_id, _object_dict(role="assistant", content=""))
                else:
                    # The terminal output may supply text/completion metadata
                    # after the last ACK. Apply the retained cursor before
                    # discarding the final transcript and truncation limits.
                    committed_history = self.truncate_history_item(
                        item_id, audio_end_ms=playback.committed_ms, playback=playback
                    )
        retain_alignment = (
            bool(self._conversation.item_audio_text_marks.get(item_id))
            and (playback is None or not playback.text_requires_complete_audio)
            and item_id not in self._conversation.heard_prefixes
        )
        if hard_truncated and (require_audio_complete or not retain_alignment):
            # Without usable alignment, retain the conservative prefix/cutoff.
            self.retire_history_calibration(response_id)
        else:
            # Ordinary aligned history keeps its cheap timing marks, just as
            # after a full ACK. A later explicit stop can shorten it accurately;
            # releasing the full snapshot prevents ACKs from expanding it.
            if retain_alignment and snapshot is not None and playback is not None:
                marks = self._conversation.item_audio_text_marks[item_id]
                total_ms = max(playback.sent_ms, playback.generated_ms)
                if max(mark.audio_end_ms for mark in marks) < total_ms:
                    # Preserve the interpolation tail before its total duration
                    # and original text length disappear with the snapshot.
                    marks.append(
                        DuplexAssistantAudioTextMark(
                            text_chars=self._message_text_len(snapshot[0]), audio_end_ms=total_ms
                        )
                    )
            self.release_response_playback(response_id)
            self.release_response_history_snapshot(response_id)
        return committed_history

    def release_finished_drain_response(self, response_id: str | None, *, require_audio_complete: bool = False) -> bool:
        """Finish a natural TTS drain, retaining any audio still awaiting ACK."""
        if (
            response_id is None
            or response_id == self.active_response_id
            or self.response_has_draining_request(response_id)
        ):
            return False
        playback = self._playback.by_response.get(response_id)
        if playback is not None:
            # A terminal event need not carry another audio chunk or repeat
            # audio_complete. Cancellation does not take this natural-end path.
            playback.audio_complete = True
        return self.finalize_response_playback(response_id, require_audio_complete=require_audio_complete)

    def clear_playback_cursor(self) -> None:
        self._playback.rollback_cutoff_ms = None
        self._playback.current = DuplexPlaybackCursor()
        if self.active_response_id is not None:
            self._playback.by_response[self.active_response_id] = self._playback.current
        else:
            self._response.last_response_turn_id = None

    def end_response(
        self,
        *,
        commit_text: bool = True,
        playback_commit_policy: str | None = None,
        preserve_request: bool = False,
        seal_status: str = STATUS_COMPLETED,
    ) -> dict[str, object] | None:
        self._log_response_aggregator()
        response_id = self._response.active_response_id
        if response_id is not None and not self.capabilities.emits_audio:
            ended_metrics = self.accumulate_response_stage_metrics(None)
            if ended_metrics:
                self._ended_response_stage_metrics[response_id] = ended_metrics
        if self.perf is not None and response_id is not None:
            self.perf.end_response(response_id)
        if self.actions is not None and response_id is not None:
            # The response boundary seals with the terminating funnel's status;
            # another response's open scope seals nothing and needs no room.
            try:
                if self.actions.open_scope_response_id == response_id:
                    self.ensure_capture_retention_room()
                self.actions.seal_active_response(response_id, seal_status)
            except ActionLedgerError as exc:
                self._defer_capture_failure(exc)
        response_input_commit_seq = self._response.active_response_input_commit_seq
        if response_input_commit_seq is None:
            response_input_commit_seq = self.input_commit_seq
        response_history_is_late = self.input_commit_seq > response_input_commit_seq
        assistant_text = "".join(self._response.assistant_text_buffer)
        if self.capabilities.emits_audio:
            assistant_text = assistant_text.strip()
        has_assistant_text = bool(assistant_text.strip())
        message: dict[str, object] | None = None
        if has_assistant_text and response_id is not None:
            self._conversation.assistant_response_snapshots[response_id] = (
                _object_dict(role="assistant", content=assistant_text),
                tuple(copy.deepcopy(self._response.assistant_audio_text_marks)),
                response_input_commit_seq,
            )
        text_slot = (
            not self.capabilities.emits_audio and f"item_{response_id}" in self._conversation.history_item_placeholders
        )
        if commit_text and has_assistant_text and (not response_history_is_late or text_slot):
            committed_text = self._playback_committed_text(
                assistant_text,
                playback_commit_policy=playback_commit_policy,
            )
        else:
            committed_text = ""
        if commit_text and committed_text:
            message = _object_dict(role="assistant", content=committed_text)
            item_id = f"item_{response_id}" if response_id is not None else None
            if item_id is not None and item_id in self._conversation.history_item_placeholders:
                self._store_history_item_message(item_id, message)
            else:
                self.append_history_message(message)
        effective_playback_policy = playback_commit_policy or self.config.playback_commit_policy
        if (
            response_id is not None
            and has_assistant_text
            and message is None
            and effective_playback_policy == DuplexPlaybackCommitPolicy.ACK_ONLY.value
        ):
            self.register_history_item(f"item_{response_id}", None)
        elif response_id is not None and not has_assistant_text:
            # Sent audio has no transcript to store, but the client still has
            # to ack it. Dropping the item makes that ack fail and leaves
            # sent_ms ahead of committed_ms, so the next response cannot start.
            playback = self.playback_for_response(response_id)
            if max(playback.sent_ms, playback.generated_ms) > 0:
                self._conversation.assistant_response_snapshots[response_id] = (
                    _object_dict(role="assistant", content=""),
                    tuple(copy.deepcopy(self._response.assistant_audio_text_marks)),
                    response_input_commit_seq,
                )
            self._discard_history_item_placeholder(f"item_{response_id}")
        self._response.assistant_text_buffer.clear()
        if not preserve_request:
            self._response.active_request_id = None
        self._response.active_response_id = None
        self._response.active_response_turn_id = None
        self._clear_response_request_timing()
        self._response.active_response_input_commit_seq = None
        self._response.active_response_awaits_input_commit = False
        # Keep draining bindings for other responses (older TTS may still play).
        self.clear_draining_for_response(response_id)
        self._clear_response_metrics()
        self.turn_state = DuplexTurnState.IDLE
        self._restore_response_config()
        return message

    def register_history_item(self, item_id: str | None, message: dict[str, object] | None) -> None:
        if not item_id:
            return
        response_id = item_id.removeprefix("item_") if item_id.startswith("item_") else None
        response_snapshot = (
            self._conversation.assistant_response_snapshots.get(response_id) if response_id is not None else None
        )
        if message is None:
            if response_snapshot is None:
                return
            self._conversation.pending_item_ids[item_id] = copy.deepcopy(response_snapshot[0])
            playback = self._playback_cursor_for_item_id(item_id)
            if (
                item_id in self._conversation.history_item_placeholders
                and playback is not None
                and playback.text_requires_complete_audio
            ):
                # Keep the assistant turn between its user inputs even when
                # unaligned audio cannot establish any heard text. A later
                # full playback ACK fills this same slot from the snapshot.
                self._store_history_item_message(item_id, _object_dict(role="assistant", content=""))
            pending_audio_ms = self._conversation.pending_truncations_ms.get(item_id)
            if pending_audio_ms is not None:
                self.truncate_history_item(
                    item_id,
                    audio_end_ms=pending_audio_ms,
                    playback=self._playback_cursor_for_item_id(item_id),
                )
            return
        if item_id in self._conversation.retired_audio_item_ids:
            # Replacing finalized context does not give the new message the
            # retired reply's audio ownership, alignment, or permanent cutoff.
            self._conversation.retired_audio_item_ids.discard(item_id)
            self._conversation.item_audio_text_marks.pop(item_id, None)
            prefix = self._conversation.heard_prefixes.pop(item_id, None)
            hard_cut = self._conversation.hard_truncations_ms.pop(item_id, None)
            stored = self._conversation.item_ids.get(item_id)
            if stored is not None:
                source = self._history_source(stored)
                hard_cut = source.hard_cutoff_ms if source.hard_cutoff_ms is not None else hard_cut
                source.hard_cutoff_ms = None
            if prefix is not None or hard_cut is not None:
                self._history_item_metadata_changed(item_id)
            self._conversation.pending_truncations_ms.pop(item_id, None)
        message = self._store_history_item_message(item_id, message)
        pending_audio_ms = self._conversation.pending_truncations_ms.get(item_id)
        self._conversation.pending_item_ids.pop(item_id, None)
        if message.get("role") == "assistant":
            if response_snapshot is not None:
                marks = list(response_snapshot[1])
            elif response_id is not None and response_id == self.active_response_id:
                marks = self._response.assistant_audio_text_marks
            else:
                # Imported or retired items do not own the latest response's marks.
                marks = []
            if marks:
                self._conversation.item_audio_text_marks[item_id] = list(marks)
        if pending_audio_ms is not None:
            self.truncate_history_item(
                item_id,
                audio_end_ms=pending_audio_ms,
                playback=self._playback_cursor_for_item_id(item_id),
            )

    def delete_history_item(self, item_id: str) -> bool:
        response_id = item_id.removeprefix("item_") if item_id.startswith("item_") else None
        audio_only = response_id is not None and self.has_audio_only_response(response_id)
        if audio_only:
            self.release_response_playback(response_id)
        message = self._conversation.item_ids.pop(item_id, None)
        self._conversation.item_audio_text_marks.pop(item_id, None)
        self._conversation.retired_audio_item_ids.discard(item_id)
        pending = self._conversation.pending_item_ids.pop(item_id, None)
        self._conversation.pending_truncations_ms.pop(item_id, None)
        self._conversation.hard_truncations_ms.pop(item_id, None)
        self._conversation.heard_prefixes.pop(item_id, None)
        removed_placeholder = self._discard_history_item_placeholder(item_id)
        if response_id is not None:
            self._conversation.assistant_response_snapshots.pop(response_id, None)
            # Deletion revokes future ACKs, so no ended reply needs its cursor.
            # This also works without calibration or before cache eviction.
            if not self.response_has_draining_request(response_id):
                self.release_response_playback(response_id)
        if message is None:
            return pending is not None or removed_placeholder or audio_only
        # Distinct response items can have identical (including empty) content.
        self._conversation.messages = [
            candidate for candidate in self._conversation.messages if candidate is not message
        ]
        self._forget_history_message(message)
        return True

    def history_audio_cutoff(self, response_id: str) -> int:
        playback = self.playback_for_response(response_id)
        cutoff = min(playback.committed_ms, max(playback.generated_ms, playback.sent_ms))
        return max(0, min(cutoff, self._conversation.hard_truncations_ms.get(f"item_{response_id}", cutoff)))

    def apply_heard_text(self, response_id: str, *, text: str, audio_end_ms: int, char_end: int) -> bool:
        """Validate an async result against the current reply and permanent cutoff."""
        item_id = f"item_{response_id}"
        if (
            self.state != DuplexSessionState.OPEN
            or self.config.playback_commit_policy != DuplexPlaybackCommitPolicy.ACK_ONLY.value
            or response_id == self.active_response_id
            or response_id not in self._conversation.assistant_response_snapshots
            or item_id not in self._conversation.item_ids
            or self.assistant_transcript(response_id) != text
            or not 0 <= char_end <= len(text)
            or audio_end_ms <= 0
            or audio_end_ms > self.history_audio_cutoff(response_id)
        ):
            return False
        self._set_heard_prefix(item_id, (text, char_end, audio_end_ms))
        self.truncate_history_item(item_id, audio_end_ms=self.history_audio_cutoff(response_id))
        # The validated prefix was applied even when it intentionally kept no
        # text. truncate_history_item's bool also serves legacy ACK semantics.
        return True

    def truncate_history_item(
        self,
        item_id: str,
        *,
        audio_end_ms: int,
        playback: DuplexPlaybackCursor | DuplexPlaybackView | None = None,
        hard: bool = False,
    ) -> bool:
        """Apply this item's heard prefix; a hard cut without audio is a no-op."""
        if hard and not self.history_item_has_audio(item_id):
            return False
        audio_end_ms = max(0, int(audio_end_ms))
        response_id = item_id.removeprefix("item_") if item_id.startswith("item_") else None
        if response_id is not None and self.history_calibration_retired(response_id):
            # Old ACKs cannot expand or shrink a finalized prefix. A stricter
            # explicit cutoff clears it because its alignment evidence expired.
            text, char_end, cutoff = self._conversation.heard_prefixes[item_id]
            if not hard or audio_end_ms >= cutoff:
                return False
            text, char_end, cutoff = "", 0, audio_end_ms
            self._record_history_hard_cutoff(item_id, audio_end_ms)
            self._set_heard_prefix(item_id, (text, char_end, cutoff))
            self._store_history_item_message(item_id, _object_dict(role="assistant", content=text[:char_end]))
            return True
        # Every history edit uses only this item's evidence. Missing evidence
        # must never fall back to another response's cursor or timing marks.
        playback = playback or self._playback_cursor_for_item_id(item_id) or DuplexPlaybackCursor()
        if hard:
            previous_cap_ms = self._conversation.hard_truncations_ms.get(item_id)
            cap_ms = audio_end_ms if previous_cap_ms is None else min(previous_cap_ms, audio_end_ms)
            if cap_ms != previous_cap_ms:
                self._conversation.hard_truncations_ms[item_id] = cap_ms
            self._record_history_hard_cutoff(item_id, cap_ms)
        hard_cap_ms = self._conversation.hard_truncations_ms.get(item_id)
        if hard_cap_ms is not None:
            audio_end_ms = min(audio_end_ms, hard_cap_ms)
        response_snapshot = (
            self._conversation.assistant_response_snapshots.get(response_id) if response_id is not None else None
        )
        if response_snapshot is not None:
            full_message, full_marks, _ = response_snapshot
            message = copy.deepcopy(full_message)
            prefix = self._conversation.heard_prefixes.get(item_id)
            if prefix is not None and not hard:
                # Ordinary ACKs are cumulative: an older ACK must not erase
                # already confirmed text. A hard truncate still only tightens.
                audio_end_ms = max(audio_end_ms, playback.committed_ms)
                if hard_cap_ms is not None:
                    audio_end_ms = min(audio_end_ms, hard_cap_ms)
            fully_played = playback.audio_complete and audio_end_ms >= max(playback.generated_ms, playback.sent_ms)
            if prefix is not None and message.get("content") == prefix[0] and not fully_played:
                keep_chars = prefix[1] if audio_end_ms >= prefix[2] else 0
                message["content"] = prefix[0][:keep_chars].rstrip()
                changed = True
            else:
                changed = self._truncate_message_to_audio_ms(
                    message,
                    audio_end_ms=audio_end_ms,
                    marks=list(full_marks),
                    playback=playback,
                )
            if not changed or self._message_text_len(message) <= 0:
                # A stricter permanent truncate must also clear a previously
                # calibrated prefix. Keep the original turn boundary in place.
                if changed and (prefix is not None or hard) and item_id in self._conversation.item_ids:
                    self._store_history_item_message(item_id, message)
                self._conversation.pending_truncations_ms[item_id] = max(0, int(audio_end_ms))
                return False
            self._store_history_item_message(item_id, message)
            if full_marks:
                self._conversation.item_audio_text_marks[item_id] = list(copy.deepcopy(full_marks))
            self._conversation.pending_item_ids.pop(item_id, None)
            self._conversation.pending_truncations_ms.pop(item_id, None)
            return True

        stored_message = self._conversation.item_ids.get(item_id)
        if stored_message is None:
            self._conversation.pending_truncations_ms[item_id] = max(0, int(audio_end_ms))
            return False
        if not hard and max(playback.sent_ms, playback.generated_ms) == 0:
            # No response snapshot or output cursor remains: this is finalized
            # history. Delayed progress ACKs cannot shorten it; only a new
            # explicit truncate may change the stored prefix.
            return False
        # Compare the resulting containers to stored authority, since the
        # truncation helper's legacy bool also reports equal-value writes.
        message = copy_history_message(stored_message)
        changed = self._truncate_message_to_audio_ms(
            message,
            audio_end_ms=audio_end_ms,
            marks=self._conversation.item_audio_text_marks.get(item_id, []),
            playback=playback,
        )
        # Explicit truncation clears content, not the turn. The command also
        # sends a playback ACK, which must still find this item even at zero.
        if changed and self._message_text_len(message) <= 0 and not hard:
            self._conversation.item_ids.pop(item_id, None)
            self._conversation.item_audio_text_marks.pop(item_id, None)
            self._conversation.retired_audio_item_ids.discard(item_id)
            self._conversation.messages = [
                candidate for candidate in self._conversation.messages if candidate is not stored_message
            ]
            self._forget_history_message(stored_message)
            if item_id.startswith("item_"):
                self._conversation.assistant_response_snapshots.pop(item_id.removeprefix("item_"), None)
        elif changed:
            self._store_history_item_message(item_id, message)
            if item_id.startswith("item_"):
                self._conversation.assistant_response_snapshots.pop(item_id.removeprefix("item_"), None)
        return changed

    def _truncate_message_to_audio_ms(
        self,
        message: dict[str, object],
        *,
        audio_end_ms: int,
        marks: list[DuplexAssistantAudioTextMark],
        playback: DuplexPlaybackCursor | DuplexPlaybackView,
    ) -> bool:
        content = message.get("content")
        if isinstance(content, str):
            keep_chars = self._text_chars_for_audio_ms(
                audio_end_ms,
                len(content),
                marks=marks,
                playback=playback,
            )
            message["content"] = content[:keep_chars].rstrip()
            return True
        if not isinstance(content, list):
            return False
        changed = False
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in {"output_audio", "audio", "audio_transcript"}:
                transcript = part.get("transcript")
                if isinstance(transcript, str):
                    keep_chars = self._text_chars_for_audio_ms(
                        audio_end_ms,
                        len(transcript),
                        marks=marks,
                        playback=playback,
                    )
                    part["transcript"] = transcript[:keep_chars].rstrip()
                    changed = True
            if part_type in {"output_text", "text"}:
                text = part.get("text")
                if isinstance(text, str):
                    keep_chars = self._text_chars_for_audio_ms(
                        audio_end_ms,
                        len(text),
                        marks=marks,
                        playback=playback,
                    )
                    part["text"] = text[:keep_chars].rstrip()
                    changed = True
        if not changed:
            return False
        return True

    @staticmethod
    def _message_text_len(message: dict[str, object]) -> int:
        content = message.get("content")
        if isinstance(content, str):
            return len(content)
        if not isinstance(content, list):
            return 0
        total = 0
        for part in content:
            if not isinstance(part, dict):
                continue
            for key in ("text", "transcript"):
                value = part.get(key)
                if isinstance(value, str):
                    total += len(value)
        return total

    def _playback_committed_text(
        self,
        assistant_text: str,
        *,
        playback_commit_policy: str | None = None,
    ) -> str:
        if not self.capabilities.emits_audio:
            # Text was emitted to the response stream. Playback policy and
            # audio alignment cannot gate a text-only reply, including cancel.
            return assistant_text
        sent_ms = max(self.playback.sent_ms, self.playback.generated_ms)
        committed_ms = self.playback.committed_ms
        policy = playback_commit_policy or self.config.playback_commit_policy
        commit_all = policy == DuplexPlaybackCommitPolicy.COMMIT_ALL_ON_DONE.value
        if self.playback.text_requires_complete_audio:
            # Unaligned text has no spoken prefix to cut at, so history gets
            # the whole answer or none of it. Under commit_all_on_done that
            # choice is the whole answer --- which is also the only thing a
            # client that never acks playback can be credited with.
            if commit_all:
                return assistant_text
            keep_chars = self._text_chars_for_audio_ms(
                committed_ms,
                len(assistant_text),
                marks=self._response.assistant_audio_text_marks,
                playback=self._playback.current,
            )
            return assistant_text[:keep_chars].rstrip()
        if sent_ms <= 0 or committed_ms >= sent_ms:
            return assistant_text
        if committed_ms <= 0:
            return assistant_text if commit_all else ""
        keep_chars = self._text_chars_for_audio_ms(
            committed_ms,
            len(assistant_text),
            marks=self._response.assistant_audio_text_marks,
            playback=self._playback.current,
        )
        if keep_chars <= 0:
            return ""
        return assistant_text[:keep_chars].rstrip()

    @staticmethod
    def _text_chars_for_audio_ms(
        audio_end_ms: int,
        text_len: int,
        *,
        marks: list[DuplexAssistantAudioTextMark],
        playback: DuplexPlaybackCursor | DuplexPlaybackView,
    ) -> int:
        if text_len <= 0:
            return 0
        audio_end_ms = max(0, int(audio_end_ms))
        if playback.text_requires_complete_audio:
            # Unaligned streams cannot establish a spoken prefix. A terminal
            # boundary plus its playback ACK can establish the whole answer.
            total_ms = max(playback.sent_ms, playback.generated_ms)
            return text_len if playback.audio_complete and total_ms > 0 and audio_end_ms >= total_ms else 0
        if not marks:
            sent_ms = max(playback.sent_ms, playback.generated_ms)
            return int(text_len * min(1.0, audio_end_ms / sent_ms)) if sent_ms > 0 else 0
        marks = sorted(
            (mark for mark in marks if mark.audio_end_ms >= 0 and mark.text_chars >= 0),
            key=lambda mark: mark.audio_end_ms,
        )
        if not marks:
            return 0
        if audio_end_ms <= 0:
            return 0
        previous_ms = 0
        previous_chars = 0
        for mark in marks:
            mark_ms = max(previous_ms, mark.audio_end_ms)
            # Marks refer to the original transcript, even after the stored
            # text was shortened. Clamp the result, not the interpolation scale.
            mark_chars = max(previous_chars, mark.text_chars)
            if audio_end_ms <= mark_ms:
                if mark_ms <= previous_ms:
                    return min(text_len, mark_chars)
                ratio = (audio_end_ms - previous_ms) / max(1, mark_ms - previous_ms)
                return min(text_len, int(previous_chars + (mark_chars - previous_chars) * max(0.0, min(1.0, ratio))))
            previous_ms = mark_ms
            previous_chars = mark_chars
        final_ms = max(playback.sent_ms, playback.generated_ms, previous_ms)
        if audio_end_ms >= final_ms or previous_chars >= text_len:
            return text_len
        ratio = (audio_end_ms - previous_ms) / max(1, final_ms - previous_ms)
        return int(previous_chars + (text_len - previous_chars) * max(0.0, min(1.0, ratio)))

    def _playback_cursor_for_item_id(self, item_id: str) -> DuplexPlaybackCursor | None:
        if not item_id.startswith("item_"):
            return None
        return self._playback.by_response.get(item_id.removeprefix("item_"))

    def _defer_capture_failure(self, exc: ActionLedgerError) -> None:
        """Record a capture-ledger failure for the runner to fail the session with."""
        if self.capture_pending_error is None:
            self.capture_pending_error = str(exc)
            self.capture_pending_error_code = exc.code

    def ensure_capture_retention_room(self) -> None:
        """Spill sealed sets past the retention window into the terminal cache.

        A live episode seals the next scope before any client collect can
        land, so the engine — not the client — makes room before every
        non-forced seal. Without a manager-installed sink the ledger's loud
        ``action_capture_retention_overflow`` stays the contract.
        """
        actions = self.actions
        sink = self.capture_retention_sink
        if actions is None or sink is None:
            return
        while True:
            oldest = actions.pop_oldest_sealed()
            if oldest is None:
                return
            sink(oldest)

    def barge_in(self) -> int:
        self._log_response_aggregator()
        if self.perf is not None:
            self.perf.cancel_epoch(self.epoch)
        if self.actions is not None:
            self.capture_listening_scope_open = False
            # Seal before the epoch bump — stale-epoch outputs are dropped below.
            cause = self.capture_epoch_cause
            self.capture_epoch_cause = None
            try:
                # A seal only happens when a scope is open; make retention room first.
                if self.actions.has_open_scope:
                    self.ensure_capture_retention_room()
                if cause is not None:
                    (
                        self.actions.seal_for_cancel()
                        if cause == "truncated_cancel"
                        else self.actions.seal_for_interruption()
                    )
                else:
                    self.actions.seal_for_interruption()
            except ActionLedgerError as exc:
                self._defer_capture_failure(exc)
        self.epoch += 1
        self.sync_fence()
        self._response.assistant_text_buffer.clear()
        self._response.assistant_audio_text_marks.clear()
        self._response.active_request_id = None
        self._response.active_response_id = None
        self._response.active_response_turn_id = None
        self._response.request_started_at_s_by_turn.clear()
        self._response.ttft_ms_by_turn.clear()
        self._response.ttft_origin_by_turn.clear()
        self._clear_response_request_timing()
        self._response.active_response_input_commit_seq = None
        self._response.active_response_awaits_input_commit = False
        self._response.draining_response_by_request.clear()
        self._clear_response_metrics()
        self._restore_response_config()
        self.turn_state = DuplexTurnState.BARGE_IN
        return self.epoch

    def mark_closing(self) -> None:
        if self.state != DuplexSessionState.CLOSED:
            self.state = DuplexSessionState.CLOSING

    def close(self) -> None:
        self._log_response_aggregator()
        if self.perf is not None:
            self.perf.close_all()
        if self.actions is not None:
            # Close bypasses the retention guard: the terminal cache drains all.
            try:
                self.actions.seal_for_close()
            except ActionLedgerError as exc:
                self._defer_capture_failure(exc)
        self.state = DuplexSessionState.CLOSED
        self.release_buffered_input_bytes()
        self._input.queued_input_bytes = 0
        self.turn_state = DuplexTurnState.IDLE
        self._response.active_response_turn_id = None
        self._response.request_started_at_s_by_turn.clear()
        self._response.ttft_ms_by_turn.clear()
        self._response.ttft_origin_by_turn.clear()
        self._clear_response_request_timing()
        self._response.active_response_input_commit_seq = None
        self._response.active_response_awaits_input_commit = False
        self._clear_response_metrics()
        self._ended_response_stage_metrics.clear()
        self._restore_response_config()

    def signal_turn(self, event_type: str, payload: Mapping[str, object] | None = None) -> TurnEvent:
        """Apply one external turn signal and return the typed ``turn.event``."""
        payload = payload or {}
        if event_type == DuplexTurnEventType.USER_STARTED.value:
            self.transition_turn(DuplexTurnState.USER_SPEAKING)
        elif event_type == DuplexTurnEventType.USER_COMMITTED.value:
            self.transition_turn(DuplexTurnState.USER_COMMITTED)
        elif event_type == DuplexTurnEventType.ASSISTANT_STARTED.value:
            self.transition_turn(DuplexTurnState.ASSISTANT_GENERATING)
        elif event_type == DuplexTurnEventType.ASSISTANT_DONE.value:
            self.transition_turn(DuplexTurnState.IDLE)
        elif event_type == DuplexTurnEventType.PLAYBACK_ACK.value:
            self.acknowledge_playback(
                _as_int(payload.get("played_ms", 0)),
                _as_optional_int(payload.get("committed_ms")),
            )
        elif event_type == DuplexTurnEventType.BARGE_IN.value:
            self.transition_turn(DuplexTurnState.BARGE_IN)
        elif event_type in {DuplexTurnEventType.CLOSE.value, DuplexTurnEventType.TIMEOUT.value}:
            self.transition_session(DuplexSessionState.CLOSING)
        return TurnEvent(event=event_type, turn_state=self.turn_state.value)

    def as_public_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "id": self.session_id,
            "state": self.state.value,
            "turn_state": self.turn_state.value,
            "epoch": self.epoch,
            "turn_id": self.turn_id,
            "active_request_id": self.active_request_id,
            "active_response_id": self.active_response_id,
            "active_response_turn_id": self.active_response_turn_id,
            "model": self.config.model,
            "modalities": list(self.config.resolved_modalities),
            "instructions": self.config.instructions,
            "voice": self.config.voice,
            "response_format": self.config.response_format,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "top_k": self.config.top_k,
            "max_tokens": self.config.max_tokens,
            "speed": self.config.speed,
            "idle_timeout_s": self.config.idle_timeout_s,
            "overlap_policy": self.config.overlap_policy,
            "overlap_short_ack_ms": self.config.overlap_short_ack_ms,
            "overlap_barge_in_ms": self.config.overlap_barge_in_ms,
            "overlap_silence_rms": self.config.overlap_silence_rms,
            "playback_commit_policy": self.config.playback_commit_policy,
            "watermarking": self.config.watermarking,
            "playback": self.playback.as_dict(),
            "capabilities": self.capabilities.as_dict(),
            "function_call_retry_policy": effective_function_call_retry_policy(
                self.capabilities, self.config.extra_body
            ),
        }
        extra_body = self.config.extra_body
        realtime_tools = _copy_list(extra_body.get("realtime_tools"))
        if realtime_tools is not None:
            payload["tools"] = realtime_tools
        realtime_tool_choice = extra_body.get("realtime_tool_choice")
        if isinstance(realtime_tool_choice, str):
            payload["tool_choice"] = realtime_tool_choice
        else:
            copied_tool_choice = _copy_mapping(realtime_tool_choice)
            if copied_tool_choice is not None:
                payload["tool_choice"] = copied_tool_choice
        realtime_metadata = _copy_mapping(extra_body.get("realtime_metadata"))
        if realtime_metadata is not None:
            payload["metadata"] = realtime_metadata
        realtime_include = _copy_list(extra_body.get("realtime_include"))
        if realtime_include is not None:
            payload["include"] = realtime_include
        realtime_prompt = _copy_mapping(extra_body.get("realtime_prompt"))
        if realtime_prompt is not None:
            payload["prompt"] = realtime_prompt
        realtime_transcription = _copy_mapping(extra_body.get("realtime_input_audio_transcription"))
        if realtime_transcription is not None:
            payload["input_audio_transcription"] = realtime_transcription
        realtime_noise_reduction = _copy_mapping(extra_body.get("realtime_input_audio_noise_reduction"))
        if realtime_noise_reduction is not None:
            payload["input_audio_noise_reduction"] = realtime_noise_reduction
        realtime_audio = _copy_mapping(extra_body.get("realtime_audio"))
        if realtime_audio is not None:
            payload["audio"] = realtime_audio
        realtime_tracing = extra_body.get("realtime_tracing")
        if isinstance(realtime_tracing, str):
            payload["tracing"] = realtime_tracing
        else:
            copied_tracing = _copy_mapping(realtime_tracing)
            if copied_tracing is not None:
                payload["tracing"] = copied_tracing
        copied_session = _copy_mapping(extra_body.get("realtime_session_payload"))
        if copied_session is not None:
            for key, value in copied_session.items():
                if key not in payload and key not in {"extra_body", "ref_audio", "tts_ref_audio"}:
                    payload[key] = value
        return payload


__all__ = [
    "ConversationHistory",
    "DuplexAppendReservation",
    "DuplexEngineSession",
    "DuplexFenceMismatchError",
    "DuplexInputAppend",
    "DuplexRequestResource",
    "InputBufferState",
    "PlaybackLedger",
    "ResponseState",
]
