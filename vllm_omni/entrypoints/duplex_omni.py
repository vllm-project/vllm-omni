# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""DuplexOmni: the Python API for full-duplex models.

Sessions run inside the engine (``DuplexSessionRunner`` on the orchestrator
loop of ``DuplexOrchestrator``). This class opens / resumes / closes them and
pipes typed ``DuplexCommand`` objects in and typed ``DuplexEvent`` objects out
through a ``DuplexSessionHandle``. It holds no session state beyond the
handle registry, so the websocket handler and ``InlineDuplexClient`` are both
thin consumers of the same surface.

Example::

    omni = DuplexOmni(model="openbmb/MiniCPM-o-4_5", trust_remote_code=True)
    async with await omni.open_session({"modalities": ["audio", "text"]}) as session:
        async def consume():
            async for event in session.events():
                if isinstance(event, AudioDelta):
                    play(event.audio)
        task = asyncio.create_task(consume())
        await session.submit(AppendAudio(audio=pcm_bytes, format="pcm16", sample_rate_hz=16000))
        await session.submit(Commit())
"""

from __future__ import annotations

import asyncio
import os
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import msgspec
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest

from vllm_omni.config.endpoint_policy import EndpointRestriction, OmniServingCapability
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands as duplex_commands
from vllm_omni.engine.duplex.commands import DuplexCommand
from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig, ResponseCreateOptions
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.events import DuplexEvent, SessionClosed
from vllm_omni.engine.duplex.messages import (
    DuplexControlResultMessage,
    DuplexSessionError,
    DuplexSessionEventMessage,
)
from vllm_omni.engine.duplex.process_engine import ProcessDuplexEngineClient
from vllm_omni.engine.duplex.session.weight_sync_fence import DuplexWeightSyncFence
from vllm_omni.engine.duplex_omni_engine import DuplexOmniEngine
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.errors import WeightUpdateConflictError
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.protocol.duplex.action_records import DuplexActionRecordSet

if TYPE_CHECKING:
    from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest

logger = init_logger(__name__)

_DEFAULT_CONTROL_TIMEOUT_S = 10.0
# A cold engine can spend tens of seconds initializing per-session state before
# the first open lands; control ops on a live session keep the short budget.
_DEFAULT_OPEN_TIMEOUT_S = 60.0


class _ProcessWorkerRuntime:
    """Entrypoint-owned factory adapter; no frontend object is sent over IPC."""

    def __init__(self, model: str, options: dict[str, Any]) -> None:
        from vllm.plugins import load_general_plugins

        from vllm_omni.entrypoints.duplex.warmup import warmup_silence_unit

        load_general_plugins()
        self.runtime = DuplexOmni(model=model, duplex_engine_backend_as_process=False, **options)
        self.model = self.runtime.model
        self.engine = self.runtime.engine
        assert isinstance(self.engine, DuplexOmniEngine)
        self.process_warmup_audio = warmup_silence_unit(self.engine.plugin)
        factory = getattr(self.engine.plugin, "startup_warmup_turn", None)
        turn = factory() if callable(factory) else None
        self.process_warmup_turn = turn if isinstance(turn, dict) else {}

    async def check_health(self) -> None:
        await self.runtime.check_health()

    def shutdown(self) -> None:
        self.runtime.shutdown()


class DuplexSessionHandle:
    """Client-side view of one engine-resident duplex session.

    Connection-independent: a websocket may detach and a later one resume the
    same handle. ``events()`` is single-consumer at any given time but may be
    re-entered after the previous iterator was closed (resume).
    """

    def __init__(self, omni: DuplexOmni, session_id: str) -> None:
        self._omni = omni
        #: Allocated by ``DuplexOmni.open_session``; unique for the engine's lifetime.
        self.session_id = session_id
        self.capabilities: DuplexCapabilities = DuplexCapabilities()
        self.public_session: dict[str, object] = {}
        self.lease_generation: int = 0
        limits = omni.duplex_session_config
        self._outbox = DuplexOutputBuffer(
            max_bytes=limits.max_pending_output_bytes_per_session,
            max_events=limits.max_pending_output_events_per_session,
        )
        self._closed = False
        self._close_reason: str | None = None
        self._closed_event = asyncio.Event()
        self._consumer_active = False

    # ---- state ----

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def close_reason(self) -> str | None:
        return self._close_reason

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"DuplexSessionHandle(session_id={self.session_id!r}, closed={self._closed})"

    # ---- input ----

    async def submit(self, command: DuplexCommand) -> None:
        """Enqueue one command in caller order; rejections arrive as ``ErrorEvent`` on ``events()``."""
        if self._closed:
            raise DuplexSessionError(
                f"duplex session {self.session_id} is closed", code="session_closed", session_id=self.session_id
            )
        await self._omni.engine.submit_command_async(self.session_id, command)

    async def append_audio(
        self,
        audio: bytes,
        *,
        format: str = "pcm16",
        sample_rate_hz: int | None = None,
        is_speech: bool | None = None,
        video_frames: Sequence[str] | None = None,
        duration_ms: int | None = None,
        audio_end_ms: int | None = None,
        hints: Mapping[str, object] | None = None,
    ) -> None:
        await self.submit(
            duplex_commands.AppendAudio(
                audio=audio,
                format=format,
                sample_rate_hz=sample_rate_hz,
                is_speech=is_speech,
                video_frames=tuple(video_frames or ()),
                duration_ms=duration_ms,
                audio_end_ms=audio_end_ms,
                hints=dict(hints or {}),
            )
        )

    async def append_text(self, text: str) -> None:
        await self.submit(duplex_commands.AppendText(text=text))

    async def commit(
        self,
        *,
        final: bool = True,
        create_response: bool | None = None,
        is_speech: bool | None = None,
    ) -> None:
        await self.submit(duplex_commands.Commit(final=final, create_response=create_response, is_speech=is_speech))

    async def create_response(self, options: ResponseCreateOptions | Mapping[str, object] | None = None) -> None:
        if isinstance(options, ResponseCreateOptions):
            payload: dict[str, object] = {
                key: value
                for key, value in (
                    ("instructions", options.instructions),
                    ("voice", options.voice),
                    ("output_audio_format", options.response_format),
                    ("temperature", options.temperature),
                    ("max_output_tokens", options.max_tokens),
                    ("speed", options.speed),
                    ("modalities", list(options.modalities) if options.modalities is not None else None),
                )
                if value is not None
            }
            if options.extra_body:
                payload["extra_body"] = dict(options.extra_body)
        else:
            payload = dict(options or {})
        await self.submit(duplex_commands.CreateResponse(options=payload))

    async def clear_input(self) -> None:
        await self.submit(duplex_commands.ClearInput())

    async def cancel_input(self) -> None:
        await self.submit(duplex_commands.CancelInput())

    async def cancel_response(self, response_id: str | None = None) -> None:
        await self.submit(duplex_commands.CancelResponse(response_id=response_id))

    async def barge_in(self) -> None:
        await self.submit(duplex_commands.BargeIn())

    async def clear_output_audio(self, response_id: str | None = None) -> None:
        await self.submit(duplex_commands.ClearOutputAudio(response_id=response_id))

    async def signal_turn(self, event: str, payload: Mapping[str, object] | None = None) -> None:
        await self.submit(duplex_commands.SignalTurn(event=event, signal_payload=dict(payload or {})))

    async def update(self, session_patch: Mapping[str, object]) -> None:
        await self.submit(duplex_commands.UpdateSession(patch=dict(session_patch)))

    async def ack_playback(
        self,
        played_ms: int,
        *,
        response_id: str | None = None,
        item_id: str | None = None,
        committed_ms: int | None = None,
    ) -> None:
        await self.submit(
            duplex_commands.AckPlayback(
                played_ms=int(played_ms),
                committed_ms=int(committed_ms) if committed_ms is not None else None,
                response_id=response_id,
                item_id=item_id,
            )
        )

    async def heartbeat(self) -> None:
        await self.submit(duplex_commands.Heartbeat())

    async def create_item(self, item: Mapping[str, object], *, previous_item_id: str | None = None) -> None:
        await self.submit(duplex_commands.CreateItem(item=dict(item), previous_item_id=previous_item_id))

    async def delete_item(self, item_id: str) -> None:
        await self.submit(duplex_commands.DeleteItem(item_id=item_id))

    async def truncate_item(self, item_id: str, *, audio_end_ms: int, content_index: int = 0) -> None:
        await self.submit(
            duplex_commands.TruncateItem(item_id=item_id, audio_end_ms=int(audio_end_ms), content_index=content_index)
        )

    async def close(self, *, reason: str = "client_close", timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S) -> None:
        if self._closed:
            return
        await self._omni.close_session(self.session_id, reason=reason, timeout=timeout)

    # ---- output ----

    async def events(self) -> AsyncIterator[DuplexEvent]:
        """Ordered public events; ends after ``session.closed`` / ``session.expired``."""
        if self._consumer_active:
            raise RuntimeError(f"duplex session {self.session_id} already has an active events() consumer")
        self._consumer_active = True
        try:
            while True:
                event = await self._outbox.get()
                if event is None:
                    return
                if not self._outbox.is_valid(event):
                    continue
                yield event
                if event.is_terminal:
                    return
        finally:
            self._consumer_active = False

    async def wait_closed(self) -> str:
        await self._closed_event.wait()
        return self._close_reason or "closed"

    def output_guard(self, event: DuplexEvent) -> AbstractContextManager[bool]:
        """Recheck held audio while committing its delivery; never await inside this guard."""
        return self._outbox.guard(event)

    def _latest_accepted_session(self) -> tuple[int, dict[str, object] | None]:
        """Newest accepted ``session.updated`` payload for wire-default apply.

        Serving-only. Not part of the public handle (``submit`` / ``events``).
        """
        return self._outbox.latest_accepted_session()

    def _observation_seq(self) -> int:
        """How many ``session.updated`` / ``error`` events this session has enqueued."""
        return self._outbox.observation_seq()

    async def _wait_for_observation(self, seen: int) -> bool:
        """Wait for a control event newer than ``seen``. False if the outbox is closed."""
        return await self._outbox.wait_for_observation(seen)

    def _arm_observation_retention(self, after_seq: int, event_id: str) -> None:
        """Keep one update's outcome until the serving reader consumes it."""
        self._outbox.arm_observation_retention(after_seq, event_id)

    def _disarm_observation_retention(self) -> None:
        """Drop the retained update outcome."""
        self._outbox.disarm_observation_retention()

    def _retained_observations_after(self, seq: int) -> tuple[DuplexEvent, ...]:
        """Control events kept for the outstanding update."""
        return self._outbox.retained_observations_after(seq)

    async def __aenter__(self) -> DuplexSessionHandle:
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        try:
            await self.close()
        except DuplexSessionError:
            pass

    # ---- internals used by DuplexOmni ----

    def _adopt(self, result: DuplexControlResultMessage) -> None:
        if result.capabilities is not None:
            self.capabilities = result.capabilities
        if result.public_session:
            self.public_session = dict(result.public_session)
        if result.lease_generation is not None:
            self.lease_generation = int(result.lease_generation)

    def _deliver(self, event: DuplexEvent) -> None:
        self._outbox.put(event)
        if isinstance(event, SessionClosed):  # SessionExpired is a SessionClosed
            self._mark_closed(event.reason or event.type)

    def _mark_closed(self, reason: str) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_reason = reason
        self._closed_event.set()
        self._outbox.close()


def _deploy_requests_process_backend(engine_kwargs: Mapping[str, Any]) -> bool:
    """Read the explicit deploy profile with the same path and validation rules as the engine."""
    from vllm_omni.config.config_factory import StageConfigFactory

    deploy = StageConfigFactory._load_user_deploy_config(engine_kwargs.get("deploy_config"))
    return deploy is not None and deploy.session_mode == "duplex" and deploy.duplex_session.engine_backend_as_process


class DuplexOmni(AsyncOmni):
    """Async Python API for full-duplex models (see module docstring).

    Construct it like ``AsyncOmni``. The pipeline must declare
    ``duplex_plugin`` and the deploy config ``session_mode: duplex``; the
    engine raises at startup otherwise. ``duplex_engine_backend_as_process=True``
    isolates the runtime from the frontend GIL and restricts this deployment
    to sessions. Omit the option to follow the deploy YAML, or pass ``False``
    to keep the runtime in process and permit model-supported chat.
    """

    session_only: bool = False
    final_output_task: asyncio.Task[None] | None
    engine: DuplexOmniEngine | ProcessDuplexEngineClient  # type: ignore[assignment]

    def _create_engine(self, **engine_kwargs: Any) -> DuplexOmniEngine:
        from vllm_omni.entrypoints.duplex.audio_encoding import encode_audio

        return DuplexOmniEngine(duplex_audio_encoder=encode_audio, **engine_kwargs)

    def __init__(
        self,
        model: str = "",
        *args: Any,
        duplex_engine_backend_as_process: bool | None = None,
        **kwargs: Any,
    ) -> None:
        if "stage_configs_path" in kwargs:
            raise ValueError("`stage_configs_path` is no longer supported; use `deploy_config` instead.")
        path = kwargs.get("deploy_config")
        if path is not None:
            if not isinstance(path, (str, os.PathLike)):
                raise TypeError("deploy_config must be a deploy YAML path or bundled filename")
            kwargs["deploy_config"] = os.fspath(path)
        if duplex_engine_backend_as_process is None:
            self.session_only = _deploy_requests_process_backend(kwargs)
        elif isinstance(duplex_engine_backend_as_process, bool):
            self.session_only = duplex_engine_backend_as_process
        else:
            raise TypeError("duplex_engine_backend_as_process must be a boolean or None")
        if self.session_only:
            if args:
                raise TypeError("The process duplex backend accepts keyword engine options only")
            self.engine = ProcessDuplexEngineClient(model, kwargs, factory=_ProcessWorkerRuntime)
            self.model = self.engine.metadata.model
            self._initialize_output_state()
            self._initialize_async_frontend()
            self.endpoint_restrictions += tuple(
                EndpointRestriction(capability, "The process duplex backend serves sessions only")
                for capability in OmniServingCapability
                if capability.runs_inference
            )
            self._weak_finalizer = weakref.finalize(self, self.engine.shutdown)
        else:
            super().__init__(model, *args, **kwargs)
        self._handles: dict[str, DuplexSessionHandle] = {}
        #: Rollbacks of resumes whose caller was cancelled mid-RPC (see ``resume_session``).
        self._resume_compensations: set[asyncio.Task[None]] = set()
        #: Initial and maximum delay between replays of an abandoned resume
        #: whose answers keep timing out.
        self._resume_replay_backoff_s: tuple[float, float] = (0.5, 5.0)

    async def generate(self, *args: Any, **kwargs: Any) -> AsyncGenerator[OmniRequestOutput, None]:
        if self.session_only:
            raise NotImplementedError("The process duplex backend serves sessions only; use open_session()")
        async for output in super().generate(*args, **kwargs):
            yield output

    async def aclose(self) -> None:
        """Release sessions and flush the process shutdown before joining it."""
        try:
            await self.close_all_sessions()
        finally:
            try:
                if isinstance(self.engine, ProcessDuplexEngineClient):
                    await self.engine.aclose()
            finally:
                self.shutdown()

    # ---- deployment facts ----

    @property
    def duplex_session_config(self) -> DuplexSessionRuntimeConfig:
        return self.engine.duplex_session_config

    @property
    def duplex_capabilities(self) -> DuplexCapabilities:
        return self.engine.duplex_capabilities

    @property
    def sessions(self) -> Mapping[str, DuplexSessionHandle]:
        return dict(self._handles)

    def active_session_count(self) -> int:
        return sum(1 for handle in self._handles.values() if not handle.closed)

    def collect_action_records(
        self,
        session_id: str,
        response_id: str | None = None,
        *,
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> DuplexActionRecordSet:
        """Pop one sealed record set of a closed session, most recent first.

        Args:
            session_id: The closed session.
            response_id: Select one response's set; ``None`` takes the most recent.
            timeout: Control-RPC timeout in seconds.

        Returns:
            The sealed ``DuplexActionRecordSet``.

        Raises:
            DuplexSessionError: ``action_capture_not_retained`` once nothing is
                retained (drain until then); ``action_capture_unsupported`` on
                the process duplex backend, which serves the wire frontend and
                exposes no in-process retrieval.
        """
        if isinstance(self.engine, ProcessDuplexEngineClient):
            raise DuplexSessionError(
                "collect_action_records is an in-process surface; the process duplex backend does not expose it",
                code="action_capture_unsupported",
                session_id=session_id,
            )
        return self.engine.collect_terminal_action_records(session_id, response_id, timeout=timeout)

    # ---- weight sync ----

    def duplex_weight_sync_state(self) -> dict[str, Any]:
        """Read the weight-sync fence: a check a driver consults, not a quiesce.

        Returns:
            ``{"armed": bool, "dirty": bool, "sessions": list[str]}``: whether
            input is refused (an update session is open, a fenced call is in
            flight, or the fence is dirty), whether a failed weight update left
            the weights mixed, and the sorted ids of the sessions whose
            appended stage requests are still live. Closing the named sessions
            and waiting for the list to empty are the driver's job.

        Raises:
            DuplexSessionError: ``unsupported_operation`` on the process duplex
                backend, which has no in-process fence.
        """
        fence = self._duplex_weight_sync_fence()
        if fence is None:
            raise DuplexSessionError(
                "duplex_weight_sync_state needs the in-process duplex engine; the process duplex backend has no fence",
                code="unsupported_operation",
            )
        return fence.state()

    def _duplex_weight_sync_fence(self) -> DuplexWeightSyncFence | None:
        """The in-process engine's fence; ``None`` on the process duplex backend, which has none."""
        engine = self.engine
        if isinstance(engine, ProcessDuplexEngineClient):
            return None
        return engine.duplex_weight_sync_fence

    def _warn_unfenced_weight_sync(self) -> None:
        logger.warning_once(
            "The weight-sync fence needs the in-process duplex engine; on the %s backend weight updates proceed "
            "unfenced while duplex sessions are open",
            type(self.engine).__name__,
        )

    @staticmethod
    def _refuse_sessions_open(fence: DuplexWeightSyncFence, operation: str) -> None:
        """Raise ``weight_sync_sessions_open`` while an open session appended data under the current weights."""
        sessions = fence.state()["sessions"]
        if sessions:
            raise DuplexSessionError(
                f"{operation} refused: duplex sessions with appended data are still open ({', '.join(sessions)}); "
                "close them before syncing weights",
                code="weight_sync_sessions_open",
                retryable=True,
            )

    @staticmethod
    def _refuse_open_update(fence: DuplexWeightSyncFence, operation: str) -> None:
        """Refuse ``operation`` while an update session is open or failed.

        Raises ``weight_sync_dirty`` after a failed update write or finish,
        else ``weight_sync_in_progress`` while an update session is open.
        """
        if fence.failed:
            raise DuplexSessionError(
                f"{operation} refused: {fence.RECOVERY_MESSAGE}",
                code="weight_sync_dirty",
                retryable=True,
            )
        if fence.updating:
            raise DuplexSessionError(
                f"{operation} refused: a weight update is in progress; retry {operation} after finish_weight_update",
                code="weight_sync_in_progress",
                retryable=True,
            )

    @contextmanager
    def _weight_write(self, operation: str) -> Iterator[DuplexWeightSyncFence | None]:
        """Keep session input fenced across the base call and its receipt."""
        fence = self._duplex_weight_sync_fence()
        if fence is None:
            self._warn_unfenced_weight_sync()
            yield None
            return
        fence.arm()
        try:
            self._refuse_sessions_open(fence, operation)
            owner = self.weight_transfer_status()["active_update_id"]
            try:
                yield fence
            except BaseException as exc:
                status = self.weight_transfer_status()
                if status["requires_recovery"]:
                    fence.mark_failed()
                elif owner is not None and status["active_update_id"] is None:
                    fence.end_update()
                elif not isinstance(exc, WeightUpdateConflictError) and operation in (
                    "update_weights",
                    "finish_weight_update",
                ):
                    fence.mark_failed()
                raise
        finally:
            fence.disarm()

    async def start_weight_update(self, update_id: str | None = None) -> dict[str, str]:
        """A replayed commit receipt does not open another update session."""
        with self._weight_write("start_weight_update") as fence:
            receipt = await super().start_weight_update(update_id)
            if fence is not None and receipt["outcome"] == "IN_PROGRESS":
                fence.begin_update()
            return receipt

    async def abort_weight_update(self, update_id: str | None = None) -> dict[str, object]:
        """Reopen input only when the base confirms that inference is safe."""
        with self._weight_write("abort_weight_update") as fence:
            receipt = await super().abort_weight_update(update_id)
            if fence is not None:
                if receipt["inference_ready"]:
                    fence.end_update()
                else:
                    fence.mark_failed()
            return receipt

    async def _run_lora_update(self, operation: str, call: Callable[[], Awaitable[bool]]) -> bool:
        """Run ``add_lora`` or ``remove_lora`` behind the fence; refused while a weight update is open or failed."""
        fence = self._duplex_weight_sync_fence()
        if fence is None:
            self._warn_unfenced_weight_sync()
            return await call()
        fence.arm()
        try:
            self._refuse_sessions_open(fence, operation)
            self._refuse_open_update(fence, operation)
            return await call()
        finally:
            fence.disarm()

    async def update_weights(
        self,
        request: WeightTransferUpdateRequest | dict | msgspec.UnsetType = msgspec.UNSET,
        *,
        update_info: dict | msgspec.UnsetType = msgspec.UNSET,
    ) -> None:
        """Send one weight chunk behind the fence; a failure marks the fence dirty."""
        with self._weight_write("update_weights"):
            if isinstance(update_info, msgspec.UnsetType):
                await super().update_weights(request)
            else:
                await super().update_weights(request, update_info=update_info)

    async def finish_weight_update(
        self, weight_version: str | None = None, update_id: str | None = None
    ) -> dict[str, str]:
        """Reopen session input only after the base confirms publication."""
        with self._weight_write("finish_weight_update") as fence:
            receipt = await super().finish_weight_update(weight_version, update_id)
            if fence is not None:
                fence.end_update()
            return receipt

    async def add_lora(self, lora_request: LoRARequest) -> bool:
        """Load a LoRA adapter behind the fence; refused while a weight update is open or failed."""
        return await self._run_lora_update("add_lora", partial(super().add_lora, lora_request))

    async def remove_lora(self, adapter_id: int) -> bool:
        """Remove a LoRA adapter behind the fence; refused while a weight update is open or failed."""
        return await self._run_lora_update("remove_lora", partial(super().remove_lora, adapter_id))

    # ---- session lifecycle ----

    @staticmethod
    def _resolve_session_config(
        config: DuplexSessionConfig | Mapping[str, object] | None,
        *,
        model: str,
    ) -> DuplexSessionConfig:
        """Build the normalized session config the engine will own (the one parse/normalize site).

        A ``session_id`` / ``id`` key inside a Realtime session object is
        ignored: Realtime clients echo the session object back, and the server
        allocates every session id.
        """
        if config is None:
            resolved = DuplexSessionConfig(model=model)
        elif isinstance(config, DuplexSessionConfig):
            resolved = config
        elif isinstance(config, Mapping):
            return DuplexSessionConfig.from_realtime(config, model=model)
        else:
            raise TypeError(f"unsupported duplex session config: {type(config).__name__}")
        if resolved.model is None:
            resolved.model = model
        return resolved.normalized()

    async def open_session(
        self,
        config: DuplexSessionConfig | Mapping[str, object] | None = None,
        *,
        timeout: float | None = _DEFAULT_OPEN_TIMEOUT_S,
        wait_for_closing_slot: bool = True,
    ) -> DuplexSessionHandle:
        """Open an engine-resident session and return its handle.

        The session id is always allocated here (``duplex-<uuid4 hex>``; never
        reused, so the id alone identifies a session) and the handle is
        registered before the open RPC, so the first event (``session.created``,
        which announces the id) can never arrive before it exists.
        """
        session_id = f"duplex-{uuid4().hex}"
        session_config = self._resolve_session_config(config, model=self.model)
        handle = DuplexSessionHandle(self, session_id)
        self._final_output_handler()
        self._handles[session_id] = handle
        try:
            result = await self.engine.open_session_async(
                session_id,
                session_config,
                output_buffer=handle._outbox,
                timeout=timeout,
                wait_for_closing_slot=wait_for_closing_slot,
            )
        except BaseException:
            handle._mark_closed("open_failed")
            if self._handles.get(session_id) is handle:
                self._handles.pop(session_id, None)
            # Dropping the handle only forgets the id here. The engine may still
            # be admitting this session -- a control timeout unregisters the RPC
            # waiter but cannot cancel the manager's open -- so a late admission
            # would hold an admission slot and a Stage0 reservation until idle
            # expiry. Send the compensating close; the manager applies it
            # immediately if the session already landed, and records it for the
            # open to honour on arrival if not.
            with suppress(Exception):
                await self.engine.close_session_async(session_id, reason="open_abandoned", timeout=timeout)
            raise
        handle._adopt(result)
        return handle

    def get_session(self, session_id: str) -> DuplexSessionHandle | None:
        return self._handles.get(session_id)

    async def resume_session(
        self,
        session_id: str,
        *,
        expected_lease_generation: int,
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
        on_abandoned: Callable[[int], Awaitable[None]] | None = None,
    ) -> DuplexSessionHandle:
        """Engine lease resume (CAS on the lease generation); returns the existing handle.

        The RPC runs to completion in an executor thread whatever happens to
        this waiter, so a caller cancelled while it is in flight does not stop
        the engine from applying the resume (lease generation bumped,
        disconnect grace cleared) for a connection that will never serve it.
        The outcome is then observed off the cancelled task. If the RPC times
        out before answering, the outcome is unknown, so the same resume is
        replayed under its control id: the engine answers a replay with the
        generation the resume produced instead of resuming again. A resume
        that landed is adopted into the handle (a later reconnect resumes
        against the real generation) and settled through ``on_abandoned`` with
        that generation; without a callback it is detached again, fenced on
        the generation, so a resume that came after it is never touched.

        ``on_abandoned`` is for callers that own an attachment concept: they
        decide whether the generation now belongs to a connection that is
        still serving (a takeover that never activated leaves the previous
        socket attached) or whether the lease goes back into disconnect grace.
        """
        handle = self._require_handle(session_id)
        control_id = uuid4().hex
        rpc = asyncio.ensure_future(
            self.engine.resume_session_async(
                session_id,
                expected_lease_generation=expected_lease_generation,
                control_id=control_id,
                timeout=timeout,
            )
        )
        try:
            result = await asyncio.shield(rpc)
        except asyncio.CancelledError:
            self._compensate_abandoned_resume(
                handle,
                rpc,
                control_id=control_id,
                expected_lease_generation=expected_lease_generation,
                timeout=timeout,
                on_abandoned=on_abandoned,
            )
            raise
        # The result carries the engine's current public session (state,
        # epoch, turn ...), which a resumed client must see, not the open-time snapshot.
        handle._adopt(result)
        return handle

    def _compensate_abandoned_resume(
        self,
        handle: DuplexSessionHandle,
        rpc: asyncio.Future[DuplexControlResultMessage],
        *,
        control_id: str,
        expected_lease_generation: int,
        timeout: float | None,
        on_abandoned: Callable[[int], Awaitable[None]] | None,
    ) -> None:
        session_id = handle.session_id

        async def observe() -> DuplexControlResultMessage | None:
            # The first attempt is the RPC the caller abandoned. A timeout
            # means its answer was dropped and the outcome is unknown: the
            # engine may have applied the resume after the waiter gave up.
            # Replaying under the same control id makes the engine answer with
            # the generation that resume produced, whether it lands now or
            # already did, and refuse if a newer resume won. A replay can time
            # out too, so this keeps replaying, with backoff, until the engine
            # answers one way or the other or the session is gone: giving up
            # on a timeout would be exactly the lost-answer window again.
            attempt: Awaitable[DuplexControlResultMessage] = rpc
            delay, ceiling = self._resume_replay_backoff_s
            while True:
                try:
                    return await attempt
                except DuplexSessionError as exc:
                    if exc.code != "timeout":
                        # Refused (conflict, unknown session, engine gone):
                        # the resume did not land, nothing to give back.
                        logger.debug("abandoned duplex resume of %s did not land: %s", session_id, exc)
                        return None
                except Exception as exc:
                    logger.debug("abandoned duplex resume of %s did not land: %s", session_id, exc)
                    return None
                if handle.closed:
                    return None
                logger.warning(
                    "abandoned duplex resume of %s lost its answer to a timeout; replaying in %.1fs", session_id, delay
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, ceiling)
                attempt = self.engine.resume_session_async(
                    session_id,
                    expected_lease_generation=expected_lease_generation,
                    control_id=control_id,
                    timeout=timeout,
                )

        async def compensate() -> None:
            result = await observe()
            if result is None:
                return
            handle._adopt(result)
            lease_generation = result.lease_generation
            if lease_generation is None:
                return
            try:
                if on_abandoned is not None:
                    await on_abandoned(lease_generation)
                else:
                    await self.engine.touch_session_async(
                        session_id,
                        activity="detach",
                        expected_lease_generation=lease_generation,
                        timeout=timeout,
                    )
            except Exception as exc:
                logger.warning("abandoned duplex resume of %s could not be settled: %s", session_id, exc)

        task = asyncio.create_task(compensate(), name=f"duplex-resume-compensation-{session_id}")
        self._resume_compensations.add(task)
        task.add_done_callback(self._resume_compensations.discard)

    async def touch_session(
        self,
        session_id: str,
        *,
        activity: str = "heartbeat",
        expected_lease_generation: int | None = None,
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> None:
        self._require_handle(session_id)
        await self.engine.touch_session_async(
            session_id,
            activity=activity,
            expected_lease_generation=expected_lease_generation,
            timeout=timeout,
        )

    async def detach_session(
        self,
        session_id: str,
        *,
        expected_lease_generation: int | None = None,
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> None:
        """Start the engine-owned disconnect grace; expiry arrives as ``session.expired``.

        ``expected_lease_generation`` names the lease the caller opened or
        resumed against; the engine refuses to detach a newer one, so a
        connection giving up its lease cannot start the grace for the lease a
        later resume owns.
        """
        await self.touch_session(
            session_id,
            activity="detach",
            expected_lease_generation=expected_lease_generation,
            timeout=timeout,
        )

    async def close_session(
        self,
        session_id: str,
        *,
        reason: str = "client_close",
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> None:
        handle = self._handles.get(session_id)
        if handle is None or handle.closed:
            return
        try:
            await self.engine.close_session_async(session_id, reason=reason, timeout=timeout)
        except Exception:
            # The engine refused or lost the close: the handle is unusable
            # either way, and it must not shadow the id in ``sessions``.
            handle._mark_closed(reason)
            self._handles.pop(session_id, None)
            raise
        # The manager emits session.closed after the stage cleanup, but the
        # event travels on the output queue: wait for it so ``events()`` ends
        # with the typed SessionClosed rather than an abrupt stop.
        try:
            await asyncio.wait_for(handle.wait_closed(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("[DuplexOmni] session.closed for %s did not arrive in time", session_id)
            handle._mark_closed(reason)
            self._handles.pop(session_id, None)

    async def close_all_sessions(self, *, reason: str = "shutdown") -> None:
        for session_id in list(self._handles):
            try:
                await self.close_session(session_id, reason=reason)
            except Exception:
                logger.exception("[DuplexOmni] failed to close session %s", session_id)

    def _require_handle(self, session_id: str) -> DuplexSessionHandle:
        handle = self._handles.get(session_id)
        if handle is None or handle.closed:
            raise DuplexSessionError(
                f"unknown or closed duplex session: {session_id}", code="unknown_session", session_id=session_id
            )
        return handle

    # ---- engine output routing ----

    def _route_engine_message(self, msg: object) -> bool:
        if not isinstance(msg, DuplexSessionEventMessage):
            return False
        handle = self._handles.get(msg.session_id)
        if handle is None:
            logger.debug("[DuplexOmni] dropping event for unknown session %s", msg.session_id)
            return True
        handle._deliver(msg.event)
        if handle.closed:
            self._handles.pop(msg.session_id, None)
        return True

    def _on_engine_dead(self, error: str) -> None:
        for handle in list(self._handles.values()):
            handle._mark_closed(f"engine_dead: {error}")
        self._handles.clear()

    def _on_frontend_shutdown(self) -> None:
        if not self.session_only:
            super()._on_frontend_shutdown()
        for handle in list(self._handles.values()):
            handle._mark_closed("shutdown")
        self._handles.clear()
        for compensation in list(self._resume_compensations):
            compensation.cancel()

    def shutdown(self, timeout: float | None = None) -> None:
        if isinstance(self.engine, ProcessDuplexEngineClient):
            self._close_async_frontend()
            self.engine.shutdown(timeout)
            self._weak_finalizer.detach()
        else:
            super().shutdown(timeout)


__all__ = ["DuplexOmni", "DuplexSessionHandle"]
