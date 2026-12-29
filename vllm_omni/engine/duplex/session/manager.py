# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Engine-side owner of duplex sessions: admission, lease reaping, command dispatch.

``DuplexOrchestrator`` hosts exactly one manager. The whole session
(``DuplexEngineSession``) lives here, owned by one ``DuplexSessionRunner`` per
session on the orchestrator loop; nothing outside the engine holds session
state.

Control operations (open / close / resume / touch) arrive as correlated RPC
messages and answer through ``result_sink``; session commands arrive one-way
as ``DuplexSessionCommandMessage`` and are pushed onto the runner's ordered
mailbox after backpressure admission. Public output uses a bounded buffer
shared with that session's consumer. The engine-wide ``output_sink`` only
carries closure notifications and errors without a live session.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import math
import operator
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable
from copy import copy as shallow_copy
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypeGuard

from opentelemetry import trace
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.commands import AppendAudio, AppendText, Commit, CreateItem, CreateResponse, DuplexCommand
from vllm_omni.engine.duplex.config import (
    DuplexConfigError,
    apply_action_capture_capability,
    apply_input_clock_capabilities,
    apply_session_stats_capability,
)
from vllm_omni.engine.duplex.contracts import (
    DuplexFence,
    DuplexStagePort,
    DuplexStageRequestContext,
    duplex_resource_request_belongs_to_session,
    duplex_resource_request_id,
)
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer, DuplexOutputOverflowError
from vllm_omni.engine.duplex.events import (
    DuplexEvent,
    ErrorEvent,
    OutputAudioCleared,
    ResponseCreated,
    ResponseDone,
    SessionClosed,
    SessionExpired,
    error_event,
)
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    CollectActionRecordsMessage,
    DuplexControlResultMessage,
    DuplexSessionCommandMessage,
    DuplexSessionError,
    DuplexSessionEventMessage,
    OpenDuplexSessionMessage,
    ResumeDuplexSessionMessage,
    TouchDuplexSessionMessage,
)
from vllm_omni.engine.duplex.plugin import (
    DuplexModelPlugin,
    DuplexRuntimeConfigError,
    clone_sampling_param,
    copy_sampling_field,
    validate_duplex_plugin_sampling,
    validate_session_tools,
)
from vllm_omni.engine.duplex.plugin import mutable_sampling_fields as _mutable_sampling_fields
from vllm_omni.engine.duplex.realtime_events import realtime_session_payload
from vllm_omni.engine.duplex.session.action_ledger import SessionActionLedger
from vllm_omni.engine.duplex.session.engine_session import (
    DuplexEngineSession,
    DuplexFenceMismatchError,
    _copy_runtime_value,
)
from vllm_omni.engine.duplex.session.input_clock import check_input_clock_supported
from vllm_omni.engine.duplex.session.lease import DuplexLeaseActivity, DuplexLeaseConfig, DuplexLeaseState
from vllm_omni.engine.duplex.session.perf_ledger import SessionPerfLedger
from vllm_omni.engine.duplex.session.tool_input import BufferedAudioItem
from vllm_omni.engine.duplex.session.weight_sync_fence import DuplexWeightSyncFence
from vllm_omni.engine.duplex.turn_detection import SileroVADBackendProvider, SmartTurnBackendProvider
from vllm_omni.engine.duplex.vad_batcher import TurnDetectionBatcher
from vllm_omni.inputs.data import disable_watermarking
from vllm_omni.protocol.duplex.action_records import DuplexActionRecordSet
from vllm_omni.tracing import SessionTrace

if TYPE_CHECKING:
    import janus
    from vllm.config import ModelConfig

    from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner
    from vllm_omni.engine.messages import EngineQueueMessage, OutputQueueWriter

logger = init_logger(__name__)


_UNHASHABLE_RUNTIME = object()
_CONFIGURED_SAMPLING_CACHE_MAX = 32
_SAMPLING_STRUCT_FIELDS = SamplingParams.__struct_fields__
_GET_SAMPLING_FIELDS = operator.attrgetter(*_SAMPLING_STRUCT_FIELDS)


def _freeze_sampling_runtime(value: object) -> object:
    """Build a strict, type-preserving hashable key for a runtime_config value."""
    vtype = type(value)
    if value is None or vtype is str or vtype is bytes or vtype is bool or vtype is int:
        return (vtype, value)
    if type(value) is float:
        if math.isnan(value):
            return _UNHASHABLE_RUNTIME
        return (float, value, math.copysign(1.0, value))
    if type(value) is dict:
        frozen_pairs: list[tuple[str, object]] = []
        append_pair = frozen_pairs.append
        for key, item in value.items():
            if type(key) is not str:
                return _UNHASHABLE_RUNTIME
            it = type(item)
            if item is None or it is str or it is bytes or it is bool or it is int:
                append_pair((key, (it, item)))
            elif it is float:
                if math.isnan(item):
                    return _UNHASHABLE_RUNTIME
                append_pair((key, (float, item, math.copysign(1.0, item))))
            else:
                frozen = _freeze_sampling_runtime(item)
                if frozen is _UNHASHABLE_RUNTIME:
                    return _UNHASHABLE_RUNTIME
                append_pair((key, frozen))
        return (dict, tuple(frozen_pairs))
    if type(value) is tuple or type(value) is list:
        if value:
            first_type = type(value[0])
            if first_type is int and all(type(item) is int for item in value):
                return (vtype, int, tuple(value))
            if first_type is str and all(type(item) is str for item in value):
                return (vtype, str, tuple(value))
        frozen_items: list[object] = []
        append_item = frozen_items.append
        for item in value:
            it = type(item)
            if item is None or it is str or it is bytes or it is bool or it is int:
                append_item((it, item))
            elif it is float:
                if math.isnan(item):
                    return _UNHASHABLE_RUNTIME
                append_item((float, item, math.copysign(1.0, item)))
            else:
                frozen = _freeze_sampling_runtime(item)
                if frozen is _UNHASHABLE_RUNTIME:
                    return _UNHASHABLE_RUNTIME
                append_item(frozen)
        return (vtype, tuple(frozen_items))
    return _UNHASHABLE_RUNTIME


def _clone_sampling_param(value: object, mutable_fields: tuple[str, ...] | None = None) -> object:
    """Detach a mutable sampling parameter from the session cache and defaults."""
    if isinstance(value, SamplingParams):
        if mutable_fields is None or type(value) is not SamplingParams or value.skip_clone:
            return clone_sampling_param(value)
        cloned = shallow_copy(value)
        for field in mutable_fields:
            setattr(cloned, field, copy_sampling_field(getattr(value, field)))
        return cloned
    clone = getattr(value, "clone", None)
    if callable(clone):
        try:
            return clone()
        except (TypeError, AttributeError, NotImplementedError):
            pass
    try:
        return deepcopy(value)
    except (TypeError, AttributeError):
        logger.debug("Sampling param %s is not deep-copyable; sharing instance", type(value).__name__)
        return value


def _clone_sampling_params(
    values: tuple[object, ...],
    mutable_fields_list: tuple[tuple[str, ...] | None, ...] | None = None,
) -> tuple[object, ...]:
    if mutable_fields_list is not None:
        return tuple(
            _clone_sampling_param(value, fields) for value, fields in zip(values, mutable_fields_list, strict=True)
        )
    return tuple(_clone_sampling_param(value) for value in values)


def _sampling_param_signature(value: object) -> object:
    if value is None or isinstance(value, str | int | float | bool):
        return (type(value), value)
    return (type(value), repr(value))


def _sampling_default_snapshot(value: object) -> object:
    """Snapshot every struct field independently of the caller's skip_clone policy."""
    if type(value) is SamplingParams:
        try:
            return deepcopy(value)
        except Exception:
            pass
    return _sampling_param_signature(value)


def _sampling_field_matches(left: Any, right: Any) -> bool:
    """Check types as well as values, including keys and nested plugin options."""
    if type(left) is not type(right):
        return False
    if type(left) is float:
        return left == right and (left != 0.0 or math.copysign(1, left) == math.copysign(1, right))
    if type(left) in (type(None), bool, int, str, bytes, RequestOutputKind):
        return left == right
    if type(left) is dict:
        return len(left) == len(right) and all(
            _sampling_field_matches(k, other_k) and _sampling_field_matches(v, other_v)
            for (k, v), (other_k, other_v) in zip(left.items(), right.items(), strict=True)
        )
    if type(left) in (list, tuple):
        return len(left) == len(right) and all(_sampling_field_matches(a, b) for a, b in zip(left, right, strict=True))
    if type(left) in (set, frozenset):
        return left == right and all(type(item) is int for item in left) and all(type(item) is int for item in right)
    return False


def _sampling_defaults_match(
    cached_snapshot: tuple[object, ...],
    defaults: tuple[object, ...],
    cached_field_tuples: tuple[tuple[Any, ...] | None, ...] | None = None,
) -> bool:
    """Compare all stages, including those following an ambiguous tensor comparison."""
    if len(cached_snapshot) != len(defaults):
        return False
    for idx, (snap, current) in enumerate(zip(cached_snapshot, defaults, strict=True)):
        if type(snap) is tuple:
            if type(current) not in (type(None), bool, int, float, str) or snap[0] is not type(current):
                return False
            if not _sampling_field_matches(snap[1], current):
                return False
            continue
        if type(snap) is not type(current):
            return False
        if type(snap) is SamplingParams:
            if getattr(current, "__dict__", None):
                return False
            try:
                snap_vals = cached_field_tuples[idx] if cached_field_tuples is not None else None
                if snap_vals is None:
                    snap_vals = _GET_SAMPLING_FIELDS(snap)
                cur_vals = _GET_SAMPLING_FIELDS(current)
                for left, right in zip(snap_vals, cur_vals, strict=True):
                    lt = type(left)
                    if lt is not type(right):
                        return False
                    if left is None or lt is bool or lt is int or lt is str or lt is bytes or lt is RequestOutputKind:
                        if left == right:
                            continue
                        return False
                    if lt is float:
                        if left == right and (left != 0.0 or math.copysign(1.0, left) == math.copysign(1.0, right)):
                            continue
                        return False
                    if (
                        (lt is list or lt is tuple or lt is dict or lt is set or lt is frozenset)
                        and not left
                        and not right
                    ):
                        continue
                    if not _sampling_field_matches(left, right):
                        return False
            except RecursionError:
                return False
            continue
        try:
            equal = snap == current
        except Exception:
            equal = None
        if not isinstance(equal, bool):
            equal = _sampling_param_signature(snap) == _sampling_param_signature(current)
        if not equal:
            return False
    return True


# Leave time for the next cleanup attempt within the realtime open deadline.
_CLOSING_ADMISSION_WAIT_S = 15.0


@dataclass(eq=False)
class _QueuedOpen:
    abandoned: bool = False


# How long sealed action records of a closed session stay collectable.
# The training driver drains within seconds of close; this is the bound for a client that never does.
TERMINAL_ACTION_RECORDS_TTL_S = 300.0

#: Every correlated control RPC the manager routes; ``accepts`` and the handler
#: table in ``__init__`` share it so a handled message can never be unroutable.
_ControlMessage = (
    OpenDuplexSessionMessage
    | CloseDuplexSessionMessage
    | ResumeDuplexSessionMessage
    | TouchDuplexSessionMessage
    | CollectActionRecordsMessage
)
_ControlHandler = Callable[[Any], Awaitable[None]]


@dataclass(frozen=True)
class _PendingRequestCleanup:
    session_id: str
    lease_generation: int
    request_ids: tuple[str, ...]
    abort: bool
    closing: _PendingSessionCleanup | None = None


@dataclass(frozen=True)
class _PendingSessionCleanup:
    """A close/expiry whose stage cleanup has not succeeded yet (retried by the reaper)."""

    kind: str
    session_id: str
    lease_generation: int
    reason: str
    submitted_request_ids: tuple[str, ...]
    reserved_request_ids: tuple[str, ...]


class DuplexSessionManager:
    def __init__(
        self,
        *,
        plugin: DuplexModelPlugin,
        stage_port: DuplexStagePort,
        output_sink: OutputQueueWriter,
        result_sink: janus.AsyncQueue[EngineQueueMessage],
        runtime_config: DuplexSessionRuntimeConfig,
        model_config: ModelConfig | None,
        admission_limit: int | None = None,
        log_stats: bool = False,
        clock: Callable[[], float] | None = None,
        executor: concurrent.futures.ThreadPoolExecutor | None = None,
        tracer: trace.Tracer | None = None,
    ) -> None:
        validate_duplex_plugin_sampling(plugin, sampling_defaults=tuple(stage_port.sampling_defaults()))
        plugin.configure_server(runtime_config)
        self.plugin = plugin
        self.tracer = tracer
        self.session_traces: dict[str, SessionTrace] = {}
        self.stage_port = stage_port
        self.model_config = model_config
        self.log_stats = bool(log_stats)
        self.runtime_config = runtime_config
        self._control_handlers: dict[type[_ControlMessage], _ControlHandler] = {
            OpenDuplexSessionMessage: self.open,
            CloseDuplexSessionMessage: self.close,
            ResumeDuplexSessionMessage: self.resume,
            TouchDuplexSessionMessage: self.touch,
            CollectActionRecordsMessage: self.collect_terminal_records,
        }
        if admission_limit is not None and (type(admission_limit) is not int or admission_limit < 0):
            raise ValueError("admission_limit must be a non-negative integer")
        self._admission_limit = admission_limit
        self._output_sink = output_sink
        self._result_sink = result_sink
        self._clock = clock or time.monotonic
        self.executor = executor or concurrent.futures.ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="duplex-session",
        )
        self._owns_executor = executor is None
        self._lease_config = DuplexLeaseConfig(
            idle_ttl_s=runtime_config.idle_ttl_s,
            disconnect_grace_s=runtime_config.disconnect_grace_s,
        )
        #: One Silero backend for the whole engine: the ONNX graph is stateless
        #: per call, so every session's detector can share it. Resolved lazily,
        #: on the first session that actually turns server VAD on.
        self.vad_backend_provider = SileroVADBackendProvider(
            model_path=getattr(runtime_config, "server_vad_model_path", None)
        )
        #: Likewise one Smart Turn classifier for every ``semantic_vad`` session.
        self.semantic_vad_backend_provider = SmartTurnBackendProvider(
            model_path=getattr(runtime_config, "semantic_vad_model_path", None)
        )
        #: A single thread that runs every session's turn detection, batching Silero
        #: across sessions; Smart Turn work goes to the session executor.
        self.turn_detection_batcher = TurnDetectionBatcher(self.executor)
        self.runners: dict[str, DuplexSessionRunner] = {}
        self._outputs: dict[str, DuplexOutputBuffer] = {}
        self._output_failed: set[str] = set()
        #: Which sessions sampled under the current weights. The frontend reads and
        #: arms it around a weight update, from its own thread.
        self.weight_sync_fence = DuplexWeightSyncFence()
        #: Sessions whose close/expiry began but whose stage cleanup has not finalized;
        #: they keep their admission slot until finalized.
        self._closing: dict[str, _PendingSessionCleanup] = {}
        #: Session ids whose ``open`` passed the capacity check and is still awaiting the plugin.
        self._admitting: set[str] = set()
        self._queued_opens: dict[str, set[_QueuedOpen]] = {}
        self._waiting_admissions: set[str] = set()
        self._admission_changed = asyncio.Event()
        #: Running opens whose caller gave up before admission finished.
        self._abandoned_opens: set[str] = set()
        self._request_index: dict[str, str] = {}
        self._session_control_tails: dict[str, asyncio.Task[None]] = {}
        self._dispatched_control_tasks: set[asyncio.Task[None]] = set()
        self._pending_request_cleanups: dict[tuple[str, int], _PendingRequestCleanup] = {}
        self._request_cleanup_tasks: dict[tuple[str, int], asyncio.Task[None]] = {}
        self._request_cleanups_in_progress: set[tuple[str, int]] = set()
        self._defaults_sampling_cache: (
            tuple[tuple[object, ...], tuple[tuple[str, ...] | None, ...], tuple[tuple[Any, ...] | None, ...]] | None
        ) = None
        self._configured_sampling_cache: OrderedDict[
            tuple[object, ...],
            tuple[tuple[object, ...], tuple[tuple[str, ...] | None, ...]],
        ] = OrderedDict()
        self._shutting_down = False
        self._direct_result_waiters: dict[int, asyncio.Future[DuplexControlResultMessage]] = {}
        # Remember only which private sampling snapshot the stage saw. The
        # context handed to a prompt builder contains mutable nested values.
        self._stage_request_sync: dict[tuple[str, int], tuple[object, ...]] = {}
        #: Sessions retained for cleanup retry after their runner is gone.
        self._session_snapshots: dict[str, DuplexEngineSession] = {}
        # Sealed record sets of closed sessions for post-close retrieval; touched
        # only on the orchestrator loop, like the rest of the manager's state.
        self._terminal_action_records: dict[str, tuple[float, list[DuplexActionRecordSet]]] = {}

    # ------------------------------------------------------------------ #
    # Views                                                              #
    # ------------------------------------------------------------------ #

    def active_count(self) -> int:
        return len(self.runners)

    def get(self, session_id: str) -> DuplexEngineSession | None:
        runner = self.runners.get(session_id)
        return runner.session if runner is not None else None

    def sessions(self) -> dict[str, DuplexEngineSession]:
        return {session_id: runner.session for session_id, runner in self.runners.items()}

    def runner_for_request_id(self, request_id: str) -> DuplexSessionRunner | None:
        session_id = self._request_index.get(request_id)
        if session_id is None:
            for candidate_id in self.runners:
                if duplex_resource_request_belongs_to_session(request_id, candidate_id):
                    session_id = candidate_id
                    break
        if session_id is None:
            return None
        return self.runners.get(session_id)

    def register_request(self, request_id: str, session_id: str) -> None:
        self._request_index[request_id] = session_id

    def unregister_request(self, request_id: str) -> None:
        self._request_index.pop(request_id, None)

    def _unregister_session_requests(self, session_id: str) -> None:
        for request_id in [rid for rid, sid in self._request_index.items() if sid == session_id]:
            self._request_index.pop(request_id, None)
        for cache_key in [key for key in self._stage_request_sync if key[0] == session_id]:
            self._stage_request_sync.pop(cache_key, None)

    async def execute_control_direct(
        self,
        message: _ControlMessage,
        *,
        operation: str,
        timeout: float | None = None,
    ) -> DuplexControlResultMessage:
        """Run a control RPC directly on the orchestrator loop without janus or router hops."""
        if self._shutting_down:
            raise DuplexSessionError("Duplex session manager shut down", code="engine_dead")
        # A resume's control_id is an idempotency key and can be replayed
        # before its predecessor answers. Correlate the dispatch itself.
        key = id(message)
        if key in self._direct_result_waiters:
            raise DuplexSessionError("Duplex control already in flight", code="control_in_flight")
        session_id = message.session_id
        future: asyncio.Future[DuplexControlResultMessage] = asyncio.get_running_loop().create_future()
        self._direct_result_waiters[key] = future

        def control_finished(_task: asyncio.Task[None]) -> None:
            # Keep the message alive until its correlation entry is gone.
            if self._direct_result_waiters.get(id(message)) is future:
                self._direct_result_waiters.pop(key)
            if not future.done():
                future.set_exception(DuplexSessionError("Duplex control ended without a reply", code="engine_error"))

        task = None
        try:
            task = self.dispatch(message)
            if task is not None:
                task.add_done_callback(control_finished)
            try:
                async with asyncio.timeout(timeout):  # type: ignore[attr-defined]
                    result = await future
            except TimeoutError as exc:
                raise DuplexSessionError(
                    f"duplex {operation} timed out for session {session_id}",
                    code="timeout",
                    retryable=True,
                    session_id=session_id,
                ) from exc
        finally:
            if not future.done():
                future.cancel()
            # Leave cancelled attempts recognizable to the publisher until
            # the handler exits, so late replies never reach the RPC router.
            if (task is None or task.done()) and self._direct_result_waiters.get(key) is future:
                self._direct_result_waiters.pop(key)
        if not result.ok:
            raise DuplexSessionError(
                result.error_message or f"duplex {operation} failed",
                code=result.error_code or "internal_error",
                retryable=result.error_retryable,
                session_id=session_id,
            )
        return result

    # ------------------------------------------------------------------ #
    # Message routing                                                    #
    # ------------------------------------------------------------------ #

    def _is_control(self, message: object) -> TypeGuard[_ControlMessage]:
        return type(message) in self._control_handlers

    def accepts(self, message: object) -> bool:
        return isinstance(message, DuplexSessionCommandMessage) or self._is_control(message)

    def dispatch(self, message: object) -> asyncio.Task[None] | None:
        """Route one engine request-queue message without blocking the request handler."""
        if isinstance(message, DuplexSessionCommandMessage):
            self._dispatch_command(message)
            return None
        if not self._is_control(message):
            raise TypeError(f"Unsupported duplex control message: {type(message).__name__}")
        if isinstance(message, OpenDuplexSessionMessage):
            return self._dispatch_open(message)
        session_id = message.session_id
        if isinstance(message, CloseDuplexSessionMessage):
            for queued in self._queued_opens.get(session_id, ()):
                queued.abandoned = True
            if session_id in self._waiting_admissions:
                # Keep the close result ordered behind the open while waking the waiter.
                self._abandon_open(session_id)

        async def handle_message() -> None:
            await self.handle(message)

        return self._run_control(session_id, f"duplex-control-{session_id}-{message.control_id}", handle_message)

    def _dispatch_open(self, message: OpenDuplexSessionMessage) -> asyncio.Task[None]:
        session_id = message.session_id
        queued = _QueuedOpen()
        pending = self._queued_opens.setdefault(session_id, set())
        pending.add(queued)

        def discard(_task: asyncio.Task[None] | None = None) -> None:
            pending.discard(queued)
            if not pending and self._queued_opens.get(session_id) is pending:
                self._queued_opens.pop(session_id)

        async def handle_open() -> None:
            discard()
            await self.open(message, queued_abandoned=queued.abandoned)

        task = self._run_control(session_id, f"duplex-control-{session_id}-{message.control_id}", handle_open)
        # A task cancelled behind its predecessor never reaches handle_open.
        task.add_done_callback(discard)
        return task

    def _run_control(
        self,
        session_id: str,
        name: str,
        operation: Callable[[], Awaitable[None]],
    ) -> asyncio.Task[None]:
        """Run one control operation after the session's previous one (per-session order)."""
        predecessor = self._session_control_tails.get(session_id)

        async def run_ordered() -> None:
            if predecessor is not None:
                # A predecessor's failure/cancellation must not poison the queue.
                # Cancelling this task still cancels the gather and propagates.
                await asyncio.gather(predecessor, return_exceptions=True)
            await operation()

        task = asyncio.create_task(run_ordered(), name=name)
        self._session_control_tails[session_id] = task
        self._track_task(task)

        def discard(completed: asyncio.Task[None]) -> None:
            if self._session_control_tails.get(session_id) is completed:
                self._session_control_tails.pop(session_id, None)

        task.add_done_callback(discard)
        return task

    def _track_task(self, task: asyncio.Task[None]) -> None:
        """Keep a background task alive until it finishes and log an escaped exception."""
        self._dispatched_control_tasks.add(task)

        def done(completed: asyncio.Task[None]) -> None:
            self._dispatched_control_tasks.discard(completed)
            if not completed.cancelled() and completed.exception() is not None:
                logger.error("duplex control task %s failed: %r", completed.get_name(), completed.exception())

        task.add_done_callback(done)

    async def handle(self, message: object) -> None:
        if self._is_control(message):
            await self._control_handlers[type(message)](message)
        elif isinstance(message, DuplexSessionCommandMessage):
            self._dispatch_command(message)
        else:
            raise TypeError(f"Unsupported duplex control message: {type(message).__name__}")

    def _dispatch_command(self, message: DuplexSessionCommandMessage) -> None:
        """Admit one command: identity check, backpressure, then the runner's ordered mailbox.

        Backpressure contract shared with the runner: a ``Commit`` that passes
        admission holds one pending-turn reservation and an ``AppendAudio``
        holds its admitted byte reservation through decoding and VAD. The
        runner then replaces it with the decoded PCM reservation without an
        intervening await, keeping pending audio charged while it is busy.

        A command refused here is answered with an ``error``. The modality and
        backpressure refusals also call ``runner.input_refused``, which gives
        an input-clocked session's refused input its acknowledgement in input
        order; a refusal because the session is closing does not. Input that
        would submit to the model is refused while the weight-sync fence holds.
        """
        runner = self.runners.get(message.session_id)
        command = message.command
        if runner is None:
            self._emit_raw(
                message.session_id,
                [
                    self._error_event(
                        "unknown_session",
                        f"Unknown or closed duplex session: {message.session_id}",
                        command=command,
                    )
                ],
            )
            return
        session = runner.session
        if runner.closing:
            self.emit(
                session,
                [
                    self._error_event(
                        "session_closed", f"Duplex session is closing: {session.session_id}", command=command
                    )
                ],
            )
            # Not ``input_refused``: an input-clocked session acknowledges only
            # inputs that arrived before it began closing (its teardown
            # acknowledgement covers them).
            return
        if isinstance(command, CreateItem):
            command = runner.tool_input.prepare_item(command)
        if isinstance(command, AppendAudio | AppendText | BufferedAudioItem | Commit | CreateResponse):
            refusal = self.weight_sync_fence.refusal()
            if refusal is not None:
                self.emit(session, [self._error_event(refusal.code, str(refusal), command=command, retryable=True)])
                runner.input_refused(command, refusal.code)
                return
        if isinstance(command, AppendText):
            if not session.capabilities.accepts_input_modality("text"):
                self.emit(
                    session,
                    [
                        self._error_event(
                            "native_text_append_unsupported", "This model does not accept text appends", command=command
                        )
                    ],
                )
                return
            if not command.text:
                self.emit(session, [self._error_event("bad_event", "Text must be non-empty", command=command)])
                return
        if isinstance(command, AppendAudio):
            has_audio = bool(command.audio)
            has_video = bool(command.video_frames)
            modality_error = session.capabilities.validate_append_modalities(has_audio=has_audio, has_video=has_video)
            if modality_error is not None:
                self.emit(
                    session,
                    [self._error_event("invalid_input_modality", modality_error, command=command)],
                )
                runner.input_refused(command, "invalid_input_modality")
                return
        if isinstance(command, AppendAudio | AppendText | BufferedAudioItem):
            limit = int(self.runtime_config.max_pending_input_bytes_per_session)
            try:
                if isinstance(command, BufferedAudioItem):
                    pending_bytes = command.pending_bytes
                elif isinstance(command, AppendText):
                    pending_bytes = len(command.text.encode("utf-8"))
                else:
                    pending_bytes = len(command.audio) + sum(len(frame) for frame in command.video_frames)
            except UnicodeEncodeError:
                self.emit(session, [self._error_event("bad_event", "Text must be valid UTF-8", command=command)])
                return
            if not session.reserve_input_bytes(pending_bytes, limit=limit, queued=True):
                self.emit(
                    session,
                    [
                        self._error_event(
                            "input_backpressure",
                            "Duplex session has too many pending input bytes",
                            command=command,
                        )
                    ],
                )
                runner.input_refused(command, "input_backpressure")
                return
        if isinstance(command, Commit | BufferedAudioItem) or (
            isinstance(command, CreateResponse) and runner.tool_input.enabled
        ):
            if not session.reserve_pending_turn(limit=int(self.runtime_config.max_pending_turns_per_session)):
                if isinstance(command, BufferedAudioItem):
                    session.release_input_bytes(command.pending_bytes, queued=True)
                self.emit(
                    session,
                    [
                        self._error_event(
                            "input_backpressure",
                            "Duplex session has too many pending input turns",
                            command=command,
                        )
                    ],
                )
                runner.input_refused(command, "input_backpressure")
                return
        runner.submit(command)

    @staticmethod
    def _error_event(
        code: str, message: str, *, command: DuplexCommand | None = None, retryable: bool | None = None
    ) -> ErrorEvent:
        return error_event(
            code,
            message,
            event_id=command.event_id if command is not None else None,
            extra=None if retryable is None else {"retryable": retryable},
        )

    # ------------------------------------------------------------------ #
    # Emission                                                           #
    # ------------------------------------------------------------------ #

    def emit(self, session: DuplexEngineSession, events: list[DuplexEvent]) -> None:
        """Bind identity and deliver through the session's bounded output."""
        self._emit_raw(session.session_id, events, epoch=session.epoch)

    def invalidate_output(self, session_id: str, response_id: str | None, *, through_epoch: int) -> None:
        output = self._outputs.get(session_id)
        if output is not None and response_id is not None:
            output.invalidate(response_id, through_epoch=through_epoch)

    def _emit_raw(
        self,
        session_id: str,
        events: list[DuplexEvent],
        *,
        epoch: int | None = None,
    ) -> None:
        ending_delivered = False
        for index, event in enumerate(events):
            try:
                self._deliver(session_id, event, epoch=epoch)
            except DuplexOutputOverflowError as exc:
                if session_id in self._output_failed:
                    return
                self._output_failed.add(session_id)
                runner = self.runners.get(session_id)
                if runner is None:
                    return
                # Projection has already marked this batch's ending as emitted.
                # Retain it instead of recursively projecting a second ending.
                terminal = next((item for item in events[index:] if isinstance(item, ResponseDone)), None)
                response_id = terminal.response_id if terminal is not None else event.response_id
                if response_id is None and not ending_delivered:
                    response_id = runner.session.active_response_id
                for recovery in runner.fail_output(str(exc), response_id=response_id, terminal=terminal):
                    try:
                        self._deliver(session_id, recovery, epoch=epoch)
                    except DuplexOutputOverflowError:
                        # A full control reserve may omit an error/response ending;
                        # session closure still has its independent terminal slot.
                        pass
                return
            ending_delivered |= isinstance(event, ResponseDone)

    def _deliver(self, session_id: str, event: DuplexEvent, *, epoch: int | None) -> None:
        event = replace(event, session_id=session_id, epoch=epoch)
        output = self._outputs.get(session_id)
        if output is not None and not isinstance(event, SessionClosed):
            if isinstance(event, OutputAudioCleared) and epoch is not None:
                self.invalidate_output(session_id, event.response_id, through_epoch=epoch)
            if session_id in self._output_failed:
                # The failure/close path has a finite reserve; stop adding ordinary output.
                if not isinstance(event, ErrorEvent) and not (
                    isinstance(event, ResponseDone) and event.status in {"failed", "cancelled"}
                ):
                    return
            output.put(event)
        else:
            if isinstance(event, SessionClosed):
                self._outputs.pop(session_id, None)
                self._output_failed.discard(session_id)
            elif not isinstance(event, ErrorEvent):
                # A closed/rolled-back session must not move late audio back into
                # the unbounded shared queue after its output buffer is removed.
                return
            # Only closure notifications and errors without a live session use the
            # engine-wide queue. Audio never accumulates there before the bounded buffer.
            self._output_sink.put_nowait(DuplexSessionEventMessage(session_id=session_id, event=event))
        session_trace = self.session_traces.get(session_id)
        if session_trace is not None:
            if isinstance(event, ResponseCreated | ResponseDone):
                response_id = event.response_id or event.response.get("id")
                if isinstance(response_id, str):
                    if isinstance(event, ResponseCreated):
                        session_trace.start_turn(response_id)
                    else:
                        session_trace.finish_turn(response_id, event.status or "completed")
            elif isinstance(event, ErrorEvent):
                session_trace.span.add_event("omni.session.error", {"error.type": event.code})
            elif isinstance(event, SessionClosed | SessionExpired):
                self.session_traces.pop(session_id).end(event.reason)

    async def _put_result(
        self,
        message: (
            OpenDuplexSessionMessage
            | CloseDuplexSessionMessage
            | ResumeDuplexSessionMessage
            | TouchDuplexSessionMessage
        ),
        *,
        operation: str,
        ok: bool,
        session: DuplexEngineSession | None = None,
        error: BaseException | None = None,
        input_index: int | None = None,
    ) -> None:
        """Answer a control message on the result sink.

        A successful answer carries the session's capabilities and public
        session object; ``input_index`` (a resume of an input-clocked session)
        is added to that object as ``session.input_index``.
        """
        error_code, error_message, error_retryable = (
            self._control_error(error) if error is not None else (None, None, False)
        )
        public_session = None
        if session is not None and ok:
            public_session = session.as_public_dict()
            # The serving layer constructs session.resumed directly from this result.
            if operation == "resume" and session.projector is not None:
                public_session = realtime_session_payload(session.projector, public_session)
            if input_index is not None:
                public_session["input_index"] = input_index
        result = DuplexControlResultMessage(
            control_id=message.control_id,
            operation=operation,
            session_id=message.session_id,
            ok=ok,
            lease_generation=session.lease_generation if session is not None else None,
            capabilities=session.capabilities if session is not None and ok else None,
            public_session=public_session,
            error_code=error_code,
            error_message=error_message,
            error_retryable=error_retryable,
        )
        await self._publish_control_result(message, result)

    async def _publish_control_result(self, message: _ControlMessage, result: DuplexControlResultMessage) -> None:
        waiter = self._direct_result_waiters.get(id(message))
        if waiter is not None:
            if not waiter.done():
                waiter.set_result(result)
            return
        await self._result_sink.put(result)

    @staticmethod
    def _control_error(error: BaseException) -> tuple[str, str, bool]:
        """Map an exception to ``(code, message, retryable)`` for a control result."""
        message = str(error)
        retryable = False
        if isinstance(error, DuplexSessionError):
            code = error.code
            retryable = error.retryable
        elif isinstance(error, DuplexRuntimeConfigError | DuplexConfigError):
            code = error.code
        elif isinstance(error, DuplexFenceMismatchError):
            code = "stale_fence"
        elif isinstance(error, KeyError):
            code = "not_found"
        elif isinstance(error, TypeError | ValueError):
            code = "invalid_argument"
        elif isinstance(error, TimeoutError):
            code = "timeout"
            retryable = True
        else:
            code = "failed_precondition"
        return code, message, retryable

    # ------------------------------------------------------------------ #
    # Sampling / stage request helpers shared with the runner            #
    # ------------------------------------------------------------------ #

    def sampling_params_for(self, session: DuplexEngineSession) -> tuple[object, ...]:
        defaults = tuple(self.stage_port.sampling_defaults())
        plugin_fn = self.plugin.configure_sampling_params
        raw_runtime = getattr(session, "_runtime_config", None)
        rt_id = id(raw_runtime) if isinstance(raw_runtime, dict) else 0
        cfg_id = id(session.config)
        watermarking = bool(session.config.watermarking)
        default_cache = self._defaults_sampling_cache
        if default_cache is not None and _sampling_defaults_match(default_cache[0], defaults, default_cache[2]):
            default_snapshot, default_mutable_fields, _ = default_cache
        else:
            default_snapshot = tuple(_sampling_default_snapshot(value) for value in defaults)
            default_mutable_fields = tuple(_mutable_sampling_fields(value) for value in default_snapshot)
            default_field_tuples = tuple(
                _GET_SAMPLING_FIELDS(value) if type(value) is SamplingParams else None for value in default_snapshot
            )
            self._defaults_sampling_cache = (default_snapshot, default_mutable_fields, default_field_tuples)
            self._configured_sampling_cache.clear()
        cached = getattr(session, "_cached_sampling_params", None)
        if (
            cached is not None
            and cached[0] == plugin_fn
            and rt_id != 0
            and cached[2] == rt_id
            and cached[3] == session.config_generation
            and cached[4] == session.config_revision
            and cached[5] == cfg_id
            and cached[6] == watermarking
            and cached[8] is default_snapshot
        ):
            # Never expose the mutable tuple elements held by the cache.
            return _clone_sampling_params(cached[7], cached[9])
        # A plugin can opt in only if configuration is a pure function of its arguments.
        mgr_cache_key: tuple[object, ...] | None = None
        cache_session = rt_id != 0 and hasattr(session, "_cached_sampling_params")
        if cache_session and getattr(self.plugin, "cache_sampling_params_across_sessions", False) is True:
            frozen_rt = _freeze_sampling_runtime(raw_runtime)
            cache_session = frozen_rt is not _UNHASHABLE_RUNTIME
            if (
                cache_session
                and session.config_generation == 0
                and all(value is None or type(value) is SamplingParams for value in defaults)
            ):
                try:
                    hash(plugin_fn)
                except TypeError:
                    pass
                else:
                    mgr_cache_key = (plugin_fn, watermarking, frozen_rt)
        hit = self._configured_sampling_cache.get(mgr_cache_key) if mgr_cache_key is not None else None
        if hit is not None and mgr_cache_key is not None:
            self._configured_sampling_cache.move_to_end(mgr_cache_key)
            configured, mutable_fields = hit
        else:
            normalized = tuple(
                snapshot if type(snapshot) is SamplingParams else value
                for snapshot, value in zip(default_snapshot, defaults, strict=True)
            )
            configured = plugin_fn(
                runtime_config=dict(session.runtime_config),
                defaults=_clone_sampling_params(normalized, default_mutable_fields),
            )
            if not isinstance(configured, tuple):
                raise TypeError("duplex plugin must return sampling parameters as a tuple")
            if len(configured) != len(defaults):
                raise ValueError("duplex plugin must return one sampling parameter per stage")
            if not watermarking:
                configured = tuple(disable_watermarking(configured))
            configured = _clone_sampling_params(configured)
            mutable_fields = tuple(_mutable_sampling_fields(value) for value in configured)
            if mgr_cache_key is not None and all(
                value is None or type(value) is SamplingParams for value in configured
            ):
                self._configured_sampling_cache[mgr_cache_key] = (configured, mutable_fields)
                if len(self._configured_sampling_cache) > _CONFIGURED_SAMPLING_CACHE_MAX:
                    self._configured_sampling_cache.popitem(last=False)
        if cache_session:
            session._cached_sampling_params = (
                plugin_fn,
                defaults,
                rt_id,
                session.config_generation,
                session.config_revision,
                cfg_id,
                watermarking,
                configured,
                default_snapshot,
                mutable_fields,
            )
        return _clone_sampling_params(configured, mutable_fields)

    @staticmethod
    def stage_request_id(fence: DuplexFence, *, stage_id: int, resumable: bool = True) -> str:
        role = f"stage{stage_id}"
        if not resumable:
            role += f"-turn{fence.turn_id}"
        return duplex_resource_request_id(fence, role)

    def ensure_stage_request(
        self,
        session: DuplexEngineSession,
        *,
        stage_id: int,
        fence: DuplexFence | None = None,
        final_stage_id: int | None = None,
        sampling_params: tuple[object, ...] | None = None,
    ) -> DuplexStageRequestContext | None:
        """Reserve the session's stage request id and register it with the stage port."""
        if stage_id >= self.stage_port.stage_count:
            return None
        effective_fence = fence or session.fence
        resumable = session.capabilities.supports_core_resumable_request
        request_id = self.stage_request_id(effective_fence, stage_id=stage_id, resumable=resumable)
        # Reservation validates against the session's accepted fence, which
        # can advance even when the old request is still registered.
        resource = session.request_resources.get((stage_id, request_id))
        session.reserve_stage_request(stage_id, request_id, fence=effective_fence)
        config = session.config.as_dict()
        config["extra_body"] = _copy_runtime_value(config["extra_body"])
        context = DuplexStageRequestContext(
            request_id=request_id,
            session_id=session.session_id,
            fence=effective_fence,
            stage_id=stage_id,
            final_stage_id=self.stage_port.stage_count - 1 if final_stage_id is None else final_stage_id,
            config_generation=session.config_generation,
            sampling_params=self.sampling_params_for(session) if sampling_params is None else sampling_params,
            session_config=config,
            runtime_config=session.runtime_config,
        )
        slot = (session.session_id, stage_id)
        has_synced = getattr(self.stage_port, "has_synced_request", None)
        snapshot = getattr(session, "_cached_sampling_params", None) if sampling_params is None else None
        if (
            snapshot is not None
            and getattr(self.plugin, "cache_sampling_params_across_sessions", False) is True
            and callable(has_synced)
        ):
            previous = self._stage_request_sync.get(slot)
            if (
                resource is not None
                and resource.fence == effective_fence
                and previous is not None
                and previous[0] is snapshot
                and previous[1:] == (request_id, effective_fence, context.final_stage_id)
                and has_synced(
                    request_id,
                    stage_id=stage_id,
                    session_id=session.session_id,
                    fence=effective_fence,
                    config_generation=session.config_generation,
                )
            ):
                self.register_request(request_id, session.session_id)
                return context
            # The stage's bridge and sampling state outlive this append.
            self.stage_port.ensure_request(
                replace(
                    context,
                    sampling_params=_clone_sampling_params(context.sampling_params),
                    session_config={key: _copy_runtime_value(value) for key, value in config.items()},
                    runtime_config=session.runtime_config,
                )
            )
            self._stage_request_sync[slot] = (snapshot, request_id, effective_fence, context.final_stage_id)
        else:
            self._stage_request_sync.pop(slot, None)
            self.stage_port.ensure_request(context)
        self.register_request(request_id, session.session_id)
        return context

    # ------------------------------------------------------------------ #
    # Control operations                                                 #
    # ------------------------------------------------------------------ #

    @property
    def admission_limit(self) -> int:
        """Local frontend budget, separate from the deployment's worker configuration."""
        return int(self.runtime_config.max_sessions) if self._admission_limit is None else self._admission_limit

    def _admission_count(self) -> int:
        return len(set(self.runners) | set(self._closing) | self._admitting)

    def _notify_admission_change(self) -> None:
        if self._waiting_admissions:
            changed = self._admission_changed
            self._admission_changed = asyncio.Event()
            changed.set()

    def _abandon_open(self, session_id: str) -> None:
        self._abandoned_opens.add(session_id)
        self._notify_admission_change()

    def _release_session_admission(self, session_id: str) -> None:
        self.stage_port.release_session(session_id)
        self.weight_sync_fence.forget(session_id)
        self._closing.pop(session_id)
        self._notify_admission_change()

    async def _wait_for_closing_slot(self, session_id: str, limit: int) -> None:
        # Bound the number of waiters to the capacity already being returned.
        if len(self._waiting_admissions) >= len(self._closing):
            return
        self._waiting_admissions.add(session_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _CLOSING_ADMISSION_WAIT_S
        try:
            while self._closing and self._admission_count() >= limit and session_id not in self._abandoned_opens:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(self._admission_changed.wait(), timeout=remaining)
                except TimeoutError:
                    break
        finally:
            self._waiting_admissions.remove(session_id)

    def _session_perf_ledger(self) -> SessionPerfLedger:
        names = getattr(self.stage_port, "duplex_stage_names", None)
        stage_names = list(names()) if callable(names) else []
        stage_count = self.stage_port.stage_count
        return SessionPerfLedger(
            stages=[
                (stage_id, stage_names[stage_id] if stage_id < len(stage_names) else f"stage{stage_id}")
                for stage_id in range(stage_count)
            ]
        )

    async def open(self, message: OpenDuplexSessionMessage, *, queued_abandoned: bool = False) -> None:
        from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

        session_id = message.session_id
        session: DuplexEngineSession | None = None
        runner: DuplexSessionRunner | None = None
        owns_open = False
        # Only the open that put the id in ``_admitting`` may take it out again:
        # a duplicate open must not release the slot the first one is holding.
        holds_admission_slot = False
        holds_replica_reservation = False
        try:
            if (
                session_id in self.runners
                or session_id in self._closing
                or session_id in self._admitting
                or session_id in self._waiting_admissions
            ):
                raise DuplexSessionError(f"Duplex session already exists: {session_id}", code="session_exists")
            owns_open = True
            if queued_abandoned:
                raise DuplexSessionError(f"Duplex session open was abandoned: {session_id}", code="session_closed")
            max_sessions = self.admission_limit
            collect_stats = bool(getattr(self.runtime_config, "collect_stats", False))
            capabilities = apply_input_clock_capabilities(
                apply_session_stats_capability(
                    apply_action_capture_capability(
                        self.plugin.deployment_capabilities(max_sessions=max_sessions),
                        self.runtime_config.allow_action_capture,
                    ),
                    collect_stats,
                ),
                message.session_config.extra_body,
                input_modalities=self.plugin.input_clock_input_modalities,
            )
            config = message.session_config.with_output_capabilities(capabilities)
            if config.action_capture and not capabilities.supports_action_capture:
                raise DuplexRuntimeConfigError(
                    "This duplex model/deployment does not support action capture "
                    "(duplex_session.allow_action_capture / supports_action_capture)",
                    code="action_capture_unsupported",
                )
            if self._admission_count() >= max_sessions:
                self.stage_port.check_session_availability(session_id)
                await self._wait_for_closing_slot(session_id, max_sessions)
                if session_id in self._abandoned_opens:
                    raise DuplexSessionError(f"Duplex session open was abandoned: {session_id}", code="session_closed")
                if self._admission_count() >= max_sessions:
                    self.stage_port.reject_session("global_capacity_exhausted")
                    raise DuplexSessionError(
                        f"duplex_session_capacity_exhausted: limit={max_sessions}",
                        code="resource_exhausted",
                        retryable=True,
                    )
            # Hold the slot across the plugin await: opens of different
            # sessions run concurrently and must not all pass the check above.
            self._admitting.add(session_id)
            holds_admission_slot = True
            if self.tracer is not None:
                self.session_traces[session_id] = SessionTrace(self.tracer, session_id, message.trace_headers)
            self.stage_port.reserve_session(session_id)
            holds_replica_reservation = True
            self.plugin.validate_client_extra_body(config.extra_body)
            check_input_clock_supported(self.plugin, config.extra_body)
            try:
                runtime_config = await self.plugin.prepare_runtime_config(config, model_config=self.model_config)
            except DuplexRuntimeConfigError:
                raise
            except ValueError as exc:
                raise DuplexRuntimeConfigError(str(exc)) from exc
            validate_session_tools(capabilities, config.extra_body)
            created = self._clock()
            session = DuplexEngineSession(
                session_id=session_id,
                created_monotonic=created,
                config=config,
                capabilities=capabilities,
                lease=DuplexLeaseState(config=self._lease_config, generation=0, last_activity=created),
                _clock=self._clock,
                _runtime_config=dict(runtime_config),
                num_stages=self.stage_port.stage_count,
                log_stats=self.log_stats,
                perf=self._session_perf_ledger() if collect_stats else None,
                actions=SessionActionLedger(session_id=session_id) if config.action_capture else None,
                # Spill target for the retention window.
                capture_retention_sink=self._capture_retention_sink(session_id),
            )
            # Validates the plugin's sampling policy for this runtime config before admission.
            initial_sampling_params = self.sampling_params_for(session)
            session.model_state = self.plugin.create_session_state()
            runner = DuplexSessionRunner(
                session=session,
                plugin=self.plugin,
                stage_port=self.stage_port,
                manager=self,
                model_config=self.model_config,
            )
            self.runners[session_id] = runner
            self._outputs[session_id] = message.output_buffer
            # Reserve the Stage0 request resource atomically with admission.
            self.ensure_stage_request(session, stage_id=0, sampling_params=initial_sampling_params)
            runner.start()
            await self._put_result(message, operation="open", ok=True, session=session)
            if session_id in self._abandoned_opens:
                # The caller timed out while we were admitting; hand the slot
                # and the stage resource straight back.
                self._abandoned_opens.discard(session_id)
                await self._close_runner(runner, kind="close", reason="open_abandoned")
        except asyncio.CancelledError:
            # A cancel (engine teardown, task cancellation) while awaiting the
            # plugin or the result sink is not an ``Exception``: without this
            # branch the runner stayed in ``runners`` with its Stage0
            # reservation, and since admission counts runners, every cancelled
            # open burned one slot for good. Nobody is answered: the caller's
            # RPC waiter is being torn down with us or times out.
            logger.info("open_duplex_session cancelled for %s; rolling the admission back", session_id)
            if holds_admission_slot and (session_trace := self.session_traces.pop(session_id, None)) is not None:
                session_trace.end("cancelled")
            await self._rollback_open(
                session_id, session=session, runner=runner, release_reservation=holds_replica_reservation
            )
            raise
        except Exception as exc:
            error_code, _, _ = self._control_error(exc)
            if holds_admission_slot and (session_trace := self.session_traces.pop(session_id, None)) is not None:
                session_trace.end("error", error_code)
            if error_code == "replica_unavailable":
                self.stage_port.reject_session(error_code)
            if error_code in {"replica_unavailable", "resource_exhausted", "session_exists"}:
                logger.info("open_duplex_session rejected: %s", exc)
            else:
                logger.exception("open_duplex_session failed: %s", exc)
            await self._rollback_open(
                session_id, session=session, runner=runner, release_reservation=holds_replica_reservation
            )
            await self._put_result(message, operation="open", ok=False, error=exc)
        finally:
            if holds_admission_slot:
                self._admitting.discard(session_id)
                if session_id not in self.runners and session_id not in self._closing:
                    self._notify_admission_change()
            if owns_open:
                self._abandoned_opens.discard(session_id)

    async def _rollback_open(
        self,
        session_id: str,
        *,
        session: DuplexEngineSession | None,
        runner: DuplexSessionRunner | None,
        release_reservation: bool = False,
    ) -> None:
        """Undo whatever an open that will not complete already did.

        The bookkeeping that decides admission (``runners`` and the session's
        request reservations) is undone synchronously first, so a second
        cancellation landing in the awaits below cannot leave the slot burned.
        The Stage0 request ids are recorded as a pending request cleanup
        before anything is awaited: if the runner shutdown or the cleanup
        itself is cancelled or fails, the reaper retries the cleanup instead
        of the orchestrator keeping the request state forever.
        """
        owned_runner = runner is not None and self.runners.get(session_id) is runner
        if owned_runner:
            self.runners.pop(session_id, None)
            self._outputs.pop(session_id, None)
        pending: _PendingRequestCleanup | None = None
        key: tuple[str, int] | None = None
        if session is not None:
            reserved = tuple(session.release_all_requests())
            self._unregister_session_requests(session_id)
            if reserved:
                key = (session_id, session.lease_generation)
                pending = _PendingRequestCleanup(
                    session_id=session_id,
                    lease_generation=session.lease_generation,
                    request_ids=reserved,
                    abort=False,
                )
                self._pending_request_cleanups[key] = pending
        if release_reservation:
            self.stage_port.release_session(session_id)
        if owned_runner and runner is not None:
            try:
                await runner.shutdown()
            except Exception:
                logger.exception("duplex open rollback: runner shutdown failed for %s", session_id)
        if pending is not None and key is not None:
            try:
                await self._complete_request_cleanup(key, pending)
            except Exception:
                logger.warning("duplex open rollback: request cleanup pending for %s; the reaper retries", session_id)

    def _require_runner(self, session_id: str) -> DuplexSessionRunner:
        runner = self.runners.get(session_id)
        if runner is None:
            raise DuplexSessionError(f"Unknown duplex session: {session_id}", code="unknown_session")
        if runner.closing:
            raise DuplexSessionError(f"Duplex session is closing: {session_id}", code="session_closed")
        return runner

    async def close(self, message: CloseDuplexSessionMessage) -> None:
        session_id = message.session_id
        runner = self.runners.get(session_id)
        if runner is None:
            if session_id in self._admitting or session_id in self._waiting_admissions:
                # Wake a capacity waiter or ask an open awaiting the plugin
                # to tear itself down before returning.
                self._abandon_open(session_id)
            # Already closing, or closed and forgotten: ids are never reused
            # (D16), so a repeated close is idempotent rather than an error.
            await self._put_result(message, operation="close", ok=True)
            return
        session = runner.session
        try:
            await self._close_runner(runner, kind="close", reason=message.reason)
        except Exception as exc:
            # The session is closed either way; only the stage cleanup is
            # outstanding and the reaper retries it while the slot stays held.
            logger.warning("close_duplex_session: stage cleanup for %s remains pending: %s", session_id, exc)
        await self._put_result(message, operation="close", ok=True, session=session)

    async def fail_sessions(self, session_ids: Iterable[str], *, reason: str) -> None:
        """Fail replica owners, including idle sessions with no submitted request."""
        for session_id in session_ids:
            runner = self.runners.get(session_id)
            if runner is None or runner.run.closing:
                continue
            # Fence every affected owner before awaiting any stage cleanup.
            runner.session.begin_close(reason=reason)
            runner.run.closing = True
            self.emit(runner.session, [error_event("replica_unavailable", reason)])
            failed_runner = runner

            async def close_failed(runner: DuplexSessionRunner = failed_runner) -> None:
                if self.runners.get(runner.session.session_id) is not runner:
                    return
                try:
                    await self._close_runner(runner, kind="expired", reason=reason)
                except Exception:
                    # As with explicit close, the reaper retries and holds capacity.
                    logger.exception("Failed replica session cleanup pending for %s", runner.session.session_id)

            # This can be called by an append whose prewarm discovered the dead
            # replica. Its teardown cancels append tasks, so never make that
            # append await the task that will cancel it.
            self._run_control(session_id, f"duplex-replica-failed-{session_id}", close_failed)

    def close_from_runner(self, runner: DuplexSessionRunner, reason: str) -> None:
        """Finish a close the runner started from its command stream (``session.close``).

        Runs on the orchestrator loop as a tracked task (the runner's worker
        cannot await its own teardown): stage requests are aborted, the
        admission slot is released and ``session.closed`` is emitted last.
        """
        session_id = runner.session.session_id
        if self.runners.get(session_id) is not runner:
            return

        async def close_runner() -> None:
            if self.runners.get(session_id) is runner:
                await self._close_runner(runner, kind="close", reason=reason)

        # Chained on the session's control tail so a control RPC issued after
        # the wire close observes the closed session, never a half-torn one.
        self._run_control(session_id, f"duplex-close-{session_id}", close_runner)

    async def _close_runner(self, runner: DuplexSessionRunner, *, kind: str, reason: str) -> None:
        """Begin an irreversible close, tear down the runner, then release stage resources.

        The session keeps its admission slot (``_closing``) until stage cleanup
        succeeded; a failed cleanup is retried by the reaper. For an explicit
        close the ``session.closed`` event is emitted only after the cleanup
        attempt, in a ``finally``, including when the cleanup failed (the
        runner used to emit it before the stage requests were aborted). A
        client that sees the event can normally open a replacement session
        right away. After a failed cleanup, a replacement at capacity may
        wait briefly for the reaper to release the slot.
        """
        session = runner.session
        if kind == "close":
            await runner.flush_capture_before_close()
            if self.runners.get(session.session_id) is not runner:
                return
        submitted = tuple(session.resource_request_ids(submitted=True))
        reserved = tuple(session.resource_request_ids(submitted=False))
        session.begin_close(reason=reason)
        pending = _PendingSessionCleanup(
            kind=kind,
            session_id=session.session_id,
            lease_generation=session.lease_generation,
            reason=reason,
            submitted_request_ids=submitted,
            reserved_request_ids=reserved,
        )
        self._closing[session.session_id] = pending
        if self.runners.get(session.session_id) is runner:
            self.runners.pop(session.session_id, None)
        emit_after_cleanup = kind in {"close", "expired"} and not runner.closed_emitted
        try:
            if kind == "expired":
                await runner.expire(reason, emit_expired=not emit_after_cleanup)
            else:
                await runner.close(reason, emit_closed=not emit_after_cleanup)
        except Exception:
            logger.exception("duplex runner %s failed for session %s", kind, session.session_id)
        session.close()
        # Stash sealed sets before the session becomes unreachable.
        self._stash_terminal_action_records(session)
        try:
            await self._finalize_pending_cleanup(pending, session)
        finally:
            # ``emit_after_cleanup`` was decided before the teardown awaits; a
            # runtime close racing them may have emitted the terminal already.
            if emit_after_cleanup and not runner.closed_emitted:
                runner.mark_closed_emitted()
                terminal: DuplexEvent = (
                    SessionExpired(reason=reason) if kind == "expired" else SessionClosed(reason=reason)
                )
                self.emit(session, [terminal])

    def _capture_retention_sink(self, session_id: str) -> Callable[[DuplexActionRecordSet], None]:
        """A live session's spill target: the manager's terminal cache.

        The ledger retains one sealed set; before the next seal the session
        spills older ones here, so a multi-turn episode never overflows. The
        entry's deadline is refreshed on every spill and the close-time stash,
        and eviction never touches a session that is still open.
        """

        def spill(set_: DuplexActionRecordSet) -> None:
            entry = self._terminal_action_records.get(session_id)
            sets = [*entry[1], set_] if entry is not None else [set_]
            self._terminal_action_records[session_id] = (self._clock() + TERMINAL_ACTION_RECORDS_TTL_S, sets)

        return spill

    def _stash_terminal_action_records(self, session: DuplexEngineSession) -> None:
        actions = session.actions
        if actions is None:
            return
        sets = actions.take_terminal_sets()
        if not sets:
            return
        # Merge with mid-session spills; a replace would drop sets the
        # retention window already moved here before the close.
        entry = self._terminal_action_records.get(session.session_id)
        merged = [*entry[1], *sets] if entry is not None else sets
        self._terminal_action_records[session.session_id] = (
            self._clock() + TERMINAL_ACTION_RECORDS_TTL_S,
            merged,
        )

    def take_terminal_action_records(
        self, session_id: str, response_id: str | None = None
    ) -> DuplexActionRecordSet | None:
        """Post-close retrieval from the terminal cache; None when absent/expired.

        The cache holds mid-session retention spills merged with the terminal
        stash. ``response_id=None`` takes the most recently sealed set. The
        caller (the engine surface) reports absence loudly instead of silently.
        A session that is still open raises: an in-flight read would take sets
        the live session spilled and the post-close drain could not return.
        """
        if self._session_is_live(session_id):
            raise DuplexSessionError(
                f"action records for session {session_id} are collectable only after it closes",
                code="action_capture_session_open",
                session_id=session_id,
            )
        entry = self._terminal_action_records.get(session_id)
        if entry is None:
            return None
        deadline, sets = entry
        if self._clock() > deadline:
            self._terminal_action_records.pop(session_id, None)
            self._log_expired_terminal_records(session_id, sets)
            return None
        if not sets:
            self._terminal_action_records.pop(session_id, None)
            return None
        if response_id is None:
            set_ = sets.pop()
        else:
            match = next((s for s in sets if s.response_id == response_id), None)
            if match is None:
                return None
            sets.remove(match)
            set_ = match
        if not sets:
            self._terminal_action_records.pop(session_id, None)
        return set_

    def _session_is_live(self, session_id: str) -> bool:
        return session_id in self.runners or session_id in self._closing or session_id in self._admitting

    def _evict_expired_terminal_action_records(self) -> None:
        """Drop past-deadline terminal records of closed sessions loudly (called by the reaper)."""
        now = self._clock()
        expired = [
            (sid, sets)
            for sid, (deadline, sets) in self._terminal_action_records.items()
            if now > deadline and not self._session_is_live(sid)
        ]
        for sid, _sets in expired:
            self._terminal_action_records.pop(sid, None)
        for sid, sets in expired:
            self._log_expired_terminal_records(sid, sets)

    def _log_expired_terminal_records(self, session_id: str, sets: list[DuplexActionRecordSet]) -> None:
        """One ERROR for an abandoned terminal cache entry, with the dropped count."""
        logger.error(
            "duplex terminal action records for session %s expired with %d uncollected sets",
            session_id,
            len(sets),
        )

    async def _finalize_pending_cleanup(
        self,
        pending: _PendingSessionCleanup,
        session: DuplexEngineSession | None,
    ) -> None:
        if pending.submitted_request_ids:
            await self.stage_port.cleanup(list(pending.submitted_request_ids), abort=True)
        if pending.reserved_request_ids:
            await self.stage_port.cleanup(list(pending.reserved_request_ids))
        if session is not None:
            session.release_all_requests()
        if self.runtime_config.replica_policy != "legacy" and self._closing.get(pending.session_id) is not pending:
            return
        self._unregister_session_requests(pending.session_id)
        if self._closing.get(pending.session_id) is pending:
            await self._release_session_window(pending.session_id)
            if self._closing.get(pending.session_id) is not pending:
                return
            self._release_session_admission(pending.session_id)
        self._session_snapshots.pop(pending.session_id, None)

    async def resume(self, message: ResumeDuplexSessionMessage) -> None:
        session: DuplexEngineSession | None = None
        try:
            runner = self._require_runner(message.session_id)
            session = runner.session
            try:
                # Keyed by the control id, so a caller that lost the answer
                # (waiter cancelled or timed out) can replay the same resume
                # to learn whether it landed instead of resuming twice.
                session.resume_lease(
                    expected_lease_generation=message.expected_lease_generation,
                    control_id=message.control_id,
                )
            except ValueError as exc:
                raise DuplexSessionError(str(exc), code="session_resume_conflict") from exc
            # An input-clocked client learns how many of its inputs reached the
            # session (``input_index`` of the latest), so it can resend exactly
            # those lost with the old connection.
            await self._put_result(
                message,
                operation="resume",
                ok=True,
                session=session,
                input_index=runner.admitted_inputs,
            )
        except Exception as exc:
            logger.exception("resume_duplex_session failed: %s", exc)
            await self._put_result(message, operation="resume", ok=False, session=session, error=exc)

    async def touch(self, message: TouchDuplexSessionMessage) -> None:
        session: DuplexEngineSession | None = None
        try:
            runner = self._require_runner(message.session_id)
            session = runner.session
            activity = DuplexLeaseActivity(message.activity)
            if activity is DuplexLeaseActivity.DETACH:
                expected = message.expected_lease_generation
                if expected is not None and expected != session.lease_generation:
                    # The caller is giving up a lease it no longer holds: a
                    # later resume owns the current one and must keep it.
                    raise DuplexSessionError(
                        f"duplex lease generation mismatch: expected {session.lease_generation}, got {expected}",
                        code="session_resume_conflict",
                    )
                session.detach_lease()
            else:
                session.touch_lease(activity)
            await self._put_result(message, operation="touch", ok=True, session=session)
        except DuplexSessionError as exc:
            # A lease touch racing the session's own close is routine: the
            # caller learns the session is gone from the result, not a fault.
            logger.debug("touch_duplex_session skipped: %s", exc)
            await self._put_result(message, operation="touch", ok=False, session=session, error=exc)
        except Exception as exc:
            logger.exception("touch_duplex_session failed: %s", exc)
            await self._put_result(message, operation="touch", ok=False, session=session, error=exc)

    # ------------------------------------------------------------------ #
    # Lease expiry / reaper                                              #
    # ------------------------------------------------------------------ #

    async def collect_terminal_records(self, message: CollectActionRecordsMessage) -> None:
        """Answer post-close ``collect_action_records`` from the terminal cache."""
        try:
            set_ = self.take_terminal_action_records(message.session_id, message.response_id)
            if set_ is None:
                raise DuplexSessionError(
                    "no retained action records for session "
                    f"{message.session_id}" + (f" response {message.response_id}" if message.response_id else ""),
                    code="action_capture_not_retained",
                    session_id=message.session_id,
                )
            error_code, error_message, error_retryable = None, None, False
        except DuplexSessionError as exc:
            set_, error_code, error_message, error_retryable = None, *self._control_error(exc)
        except Exception as exc:
            logger.exception("collect_action_records failed: %s", exc)
            set_, (error_code, error_message, error_retryable) = None, self._control_error(exc)
        result = DuplexControlResultMessage(
            control_id=message.control_id,
            operation="collect_action_records",
            session_id=message.session_id,
            ok=set_ is not None,
            error_code=error_code,
            error_message=error_message,
            error_retryable=error_retryable,
            action_records=set_.to_wire() if set_ is not None else None,
        )
        await self._publish_control_result(message, result)

    async def reaper_loop(self, shutdown_event: asyncio.Event) -> None:
        interval = float(self.runtime_config.reaper_interval_s)
        while not shutdown_event.is_set():
            try:
                await asyncio.wait_for(shutdown_event.wait(), timeout=interval)
            # The timeout is this loop's tick. asyncio.TimeoutError is not the builtin
            # TimeoutError before Python 3.11, so catch both or the tick escapes the loop.
            except (TimeoutError, asyncio.TimeoutError):
                try:
                    await self.reap_expired()
                except Exception:
                    logger.exception("[DuplexSessionManager] expiry cleanup failed; retrying on next tick")

    async def reap_expired(self, now: float | None = None) -> int:
        completed = 0
        effective_now = self._clock() if now is None else now
        # past-deadline terminal action records are dropped loudly.
        self._evict_expired_terminal_action_records()
        # Retry request cleanups recorded by the orchestrator error paths.
        for key, request_cleanup in list(self._pending_request_cleanups.items()):
            if key in self._request_cleanups_in_progress:
                continue
            try:
                await self._complete_request_cleanup(key, request_cleanup)
            except Exception as exc:
                logger.warning(
                    "duplex request cleanup remains pending for session %s: %s",
                    request_cleanup.session_id,
                    exc,
                )
                continue
            completed += 1
        # Retry closes/expiries whose stage cleanup failed.
        for session_id, session_cleanup in list(self._closing.items()):
            if session_id in self.runners:
                continue
            if session_cleanup.kind == "request_cleanup" and any(
                key[0] == session_id for key in self._pending_request_cleanups
            ):
                # The stage cleanup is owned by the request-cleanup path (orchestrator
                # or the retry above); ``finalize_closed_sessions`` releases the slot.
                continue
            try:
                await self._finalize_pending_cleanup(session_cleanup, self._session_snapshots.get(session_id))
            except Exception as exc:
                logger.warning(
                    "duplex %s cleanup remains pending for session %s: %s",
                    session_cleanup.kind,
                    session_id,
                    exc,
                )
                continue
            completed += 1
        # Expire leases.
        for session_id, runner in list(self.runners.items()):
            lease = runner.session.lease
            if lease.disconnect_grace_expired(effective_now):
                reason = "disconnect_grace_expired"
            elif lease.idle_expired(effective_now):
                reason = "idle_ttl_expired"
            else:
                continue
            self._session_snapshots[session_id] = runner.session
            try:
                await self._close_runner(runner, kind="expired", reason=reason)
            except Exception as exc:
                logger.warning("duplex expiry cleanup remains pending for session %s: %s", session_id, exc)
                continue
            completed += 1
        return completed

    # ------------------------------------------------------------------ #
    # Request-triggered cleanup (orchestrator error paths)               #
    # ------------------------------------------------------------------ #

    def close_sessions_for_request_ids(
        self,
        request_ids: list[str],
        *,
        abort: bool = False,
        cleanup_in_progress: bool = False,
    ) -> dict[str, list[str]]:
        request_id_set = set(request_ids)
        closed: dict[str, list[str]] = {}
        for session_id, runner in list(self.runners.items()):
            session = runner.session
            stale = session.resource_request_ids()
            if request_id_set.isdisjoint(stale):
                continue
            if not session.begin_close(reason="request_cleanup"):
                continue
            closed[session_id] = stale
            key = (session_id, session.lease_generation)
            existing = self._pending_request_cleanups.get(key)
            merged = tuple(dict.fromkeys([*(existing.request_ids if existing is not None else ()), *stale]))
            closing = _PendingSessionCleanup(
                kind="request_cleanup",
                session_id=session_id,
                lease_generation=session.lease_generation,
                reason="request_cleanup",
                submitted_request_ids=(),
                reserved_request_ids=(),
            )
            self._pending_request_cleanups[key] = _PendingRequestCleanup(
                session_id=session_id,
                lease_generation=session.lease_generation,
                request_ids=merged,
                abort=abort or (existing.abort if existing is not None else False),
                closing=closing,
            )
            if cleanup_in_progress:
                self._request_cleanups_in_progress.add(key)
            # Tear the runner down in the background; the orchestrator owns the stage cleanup.
            self._session_snapshots[session_id] = session
            self._closing[session_id] = closing
            self.runners.pop(session_id, None)
            task = asyncio.create_task(runner.expire("request_cleanup"), name=f"duplex-request-cleanup-{session_id}")
            self._track_task(task)
        return closed

    def defer_request_cleanups(self, session_ids: Iterable[str]) -> None:
        session_id_set = set(session_ids)
        active_keys = {key for key in self._request_cleanups_in_progress if key[0] in session_id_set}
        self._request_cleanups_in_progress.difference_update(active_keys)

    async def finalize_closed_sessions(self, session_ids: Iterable[str]) -> None:
        for session_id in set(session_ids):
            closing = self._closing.get(session_id)
            if closing is not None:
                await self._release_session_window(session_id)
                if self._closing.get(session_id) is not closing:
                    continue
            for key in list(self._pending_request_cleanups):
                if key[0] == session_id:
                    self._pending_request_cleanups.pop(key, None)
                    self._request_cleanups_in_progress.discard(key)
            session = self._session_snapshots.pop(session_id, None)
            if session is not None and session.lease.terminal_reason is not None:
                session.release_all_requests()
                session.close()
                self._stash_terminal_action_records(session)
            if closing is not None:
                self._release_session_admission(session_id)
            self._unregister_session_requests(session_id)

    async def _release_session_window(self, session_id: str) -> None:
        release = getattr(self.stage_port, "release_session_window", None)
        if release is not None:
            await release(session_id)

    async def _complete_request_cleanup(
        self,
        key: tuple[str, int],
        pending: _PendingRequestCleanup,
    ) -> None:
        task = self._request_cleanup_tasks.get(key)
        if task is not None and task.done():
            self._request_cleanup_tasks.pop(key, None)
            task = None
        if task is None:
            task = asyncio.create_task(
                self._run_request_cleanup(key, pending),
                name=f"duplex-request-cleanup-{pending.session_id}",
            )
            self._request_cleanup_tasks[key] = task

            def discard(completed: asyncio.Task[None]) -> None:
                if self._request_cleanup_tasks.get(key) is completed:
                    self._request_cleanup_tasks.pop(key, None)

            task.add_done_callback(discard)
        await asyncio.shield(task)

    async def _run_request_cleanup(self, key: tuple[str, int], pending: _PendingRequestCleanup) -> None:
        await self.stage_port.cleanup(list(pending.request_ids), abort=pending.abort)
        is_current = self._pending_request_cleanups.get(key) is pending
        # An open rollback has no closing owner. Its cleanup can finish after
        # the same id is admitted again, even with the same lease generation.
        # Preserve legacy finalization; only placement owners require this fence.
        if self.runtime_config.replica_policy == "legacy" or (
            is_current and pending.closing is not None and self._closing.get(pending.session_id) is pending.closing
        ):
            await self.finalize_closed_sessions([pending.session_id])
        elif is_current:
            self._pending_request_cleanups.pop(key, None)
            self._request_cleanups_in_progress.discard(key)

    # ------------------------------------------------------------------ #
    # Shutdown                                                           #
    # ------------------------------------------------------------------ #

    async def shutdown(self) -> None:
        self._shutting_down = True
        for waiter in self._direct_result_waiters.values():
            if not waiter.done():
                waiter.set_exception(DuplexSessionError("Duplex session manager shut down", code="engine_dead"))
        self._direct_result_waiters.clear()
        session_ids = set(self.runners) | set(self._closing) | self._admitting
        runners = list(self.runners.values())
        self.runners.clear()
        # No open may publish a new runner while shutdown awaits existing ones.
        controls = self._dispatched_control_tasks.copy()
        for task in controls:
            task.cancel()
        for runner in runners:
            try:
                await runner.shutdown()
            except Exception:
                logger.exception("duplex runner shutdown failed for %s", runner.session.session_id)
        tasks = self._dispatched_control_tasks | set(self._request_cleanup_tasks.values())
        for task in tasks - controls:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for session_trace in self.session_traces.values():
            session_trace.end("shutdown")
        self.session_traces.clear()
        for session_id in session_ids:
            self.stage_port.release_session(session_id)
            self.weight_sync_fence.forget(session_id)
        self._session_control_tails.clear()
        self._closing.clear()
        self._session_snapshots.clear()
        self._configured_sampling_cache.clear()
        self._defaults_sampling_cache = None
        self._stage_request_sync.clear()
        self._request_index.clear()
        self._outputs.clear()
        self._output_failed.clear()
        self.turn_detection_batcher.close()
        if self._owns_executor:
            self.executor.shutdown(wait=False, cancel_futures=True)


__all__ = ["DuplexSessionManager"]
