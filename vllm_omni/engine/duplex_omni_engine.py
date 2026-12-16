# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""DuplexOmniEngine: the duplex engine sibling of ``AsyncOmniEngine``.

It is deliberately small. The engine base owns the stage processes, the
orchestrator thread and the correlated RPC transport; this class only knows
how duplex session messages enter the engine (open/close/resume/touch through
correlated RPC, session commands one-way) and which orchestrator to build
(``DuplexOrchestrator`` with the model plugin loaded).
"""

from __future__ import annotations

import asyncio
import queue
import uuid
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.engine.duplex.config import (
    DuplexCapabilities,
    DuplexSessionConfig,
    apply_action_capture_capability,
    apply_session_stats_capability,
)
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    CollectActionRecordsMessage,
    DuplexControlResultMessage,
    DuplexSessionCommandMessage,
    DuplexSessionError,
    DuplexSessionFallbackFailedMessage,
    DuplexSessionFallbackOutputMessage,
    DuplexSessionFallbackStartedMessage,
    OpenDuplexSessionMessage,
    ResumeDuplexSessionMessage,
    TouchDuplexSessionMessage,
)
from vllm_omni.engine.duplex.plugin import (
    DuplexModelPlugin,
    EncodeAudio,
    load_duplex_plugin,
    validate_duplex_replica_policy,
)
from vllm_omni.engine.duplex.session.weight_sync_fence import DuplexWeightSyncFence
from vllm_omni.engine.messages import EngineQueueMessage
from vllm_omni.engine.orchestrator import OrchestratorBase
from vllm_omni.protocol.duplex.action_records import DuplexActionRecordSet
from vllm_omni.tracing import capture_trace_headers

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.commands import DuplexCommand
    from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer

logger = init_logger(__name__)

_DEFAULT_CONTROL_TIMEOUT_S = 10.0
# Opening a session also initializes per-session runner state (session runner,
# talker admission, first stage reservation), so the first open on a cold engine
# can take tens of seconds while later opens are fast. Keep the short control
# budget for control ops on a live session and give open its own budget, or a
# cold start fails the first open with a spurious timeout (#9072).
_DEFAULT_OPEN_TIMEOUT_S = 60.0
_COMMAND_PUT_TIMEOUT_S = 30.0


class DuplexOmniEngine(AsyncOmniEngine):
    """Engine for full-duplex models; sessions run inside ``DuplexOrchestrator``."""

    plugin: DuplexModelPlugin | None = None
    #: Set by ``_validate_deployment`` from the deploy config before any stage starts.
    duplex_session_config: DuplexSessionRuntimeConfig
    #: Local startup warmup uses the same ownership and budget as session admission.
    duplex_frontend_group_count: int
    duplex_frontend_max_sessions: int
    #: The sessions' weight-sync fence, armed by the frontend around a weight update.
    duplex_weight_sync_fence: DuplexWeightSyncFence

    # Any: **kwargs is forwarded verbatim to ``OmniEngineBase.__init__``.
    def __init__(
        self, model: str, *, duplex_audio_encoder: EncodeAudio, allow_chat_fallback: bool = True, **kwargs: Any
    ) -> None:
        # Injected by ``DuplexOmni`` (entrypoint layer): the engine package
        # knows how to hand model audio to the plugin, not how to encode it.
        self._audio_encoder = duplex_audio_encoder
        self._allow_chat_fallback = allow_chat_fallback
        super().__init__(model, **kwargs)

    # ---- orchestrator construction (orchestrator thread) ----

    def _validate_deployment(self) -> None:
        """Load the plugin and check the scheduler contract before any stage process starts."""
        pipeline_config = self.pipeline_config
        plugin_path = getattr(pipeline_config, "duplex_plugin", None) if pipeline_config is not None else None
        if pipeline_config is None:
            raise ValueError(
                f"{self.model!r}: the model pipeline could not be resolved (models with custom HF code "
                "such as MiniCPM-o need trust_remote_code=True)"
            )
        if not plugin_path:
            raise ValueError(f"{self.model!r} is not a duplex model: the pipeline declares no duplex_plugin")
        deploy_config = self.deploy_config
        if deploy_config is None:
            raise ValueError("DuplexOmniEngine requires a deploy config with session_mode: duplex (none resolved)")
        if getattr(deploy_config, "session_mode", "turn") != "duplex":
            raise ValueError(
                "DuplexOmniEngine requires a deploy config with session_mode: duplex "
                f"(got {getattr(deploy_config, 'session_mode', None)!r})"
            )
        self.duplex_session_config = deploy_config.duplex_session
        self.plugin = load_duplex_plugin(plugin_path, self._audio_encoder)
        self.plugin.configure_pipeline(pipeline_config)
        self.plugin.configure_server(self.duplex_session_config)
        if not self._allow_chat_fallback and self.duplex_capabilities.supports_chat_fallback:
            raise ValueError("chat fallback requires the in-process duplex backend")
        validate_duplex_replica_policy(self.plugin, self.duplex_session_config)

    def _initialize_stages(self, stage_init_timeout: int) -> None:
        assert self.plugin is not None, "_validate_deployment() must run before the stages are initialized"
        self.plugin.configure_resolved_stages(
            self.stage_configs, local_full_pipeline=not self.single_stage_mode and self._single_stage_id_filter is None
        )
        super()._initialize_stages(stage_init_timeout)

    # Any: signature of the ``OmniEngineBase._create_orchestrator`` seam it overrides.
    def _create_orchestrator(self, **orchestrator_kwargs: Any) -> OrchestratorBase:
        from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator

        assert self.plugin is not None, "_validate_deployment() must run before the orchestrator is created"
        assert self.pipeline_config is not None, "Duplex deployment must resolve a model pipeline"
        # ``self.async_chunk`` is the deploy-resolved flag (per-stage connector
        # override included). Plugins that gate their own streaming on it
        # receive it here, before any session can be admitted.
        self.plugin.configure_async_chunk(enabled=bool(self.async_chunk))
        # Match the frontend's comprehension-stage selection. An optional ASR
        # stage does not own the served model's tokenizer or prompt policy.
        pipeline_config = self.pipeline_config
        assert pipeline_config is not None, "_validate_deployment() must resolve a pipeline before startup"
        model_stage_id = next((stage.stage_id for stage in pipeline_config.stages if stage.owns_tokenizer), 0)
        stage_vllm_config = self.stage_pools[model_stage_id].stage_vllm_config if self.stage_pools else None
        model_config = getattr(stage_vllm_config, "model_config", None)
        client_config = self._client_config or {}
        orchestrator = DuplexOrchestrator(
            plugin=self.plugin,
            duplex_session_config=self.duplex_session_config,
            model_config=model_config,
            frontend_count=int(client_config.get("client_count", 1)),
            frontend_index=int(client_config.get("client_index", 0)),
            **orchestrator_kwargs,
        )
        self.duplex_weight_sync_fence = orchestrator.session_manager.weight_sync_fence
        placement = orchestrator.replica_placement
        self.duplex_frontend_group_count = placement.live_group_count if placement is not None else 1
        self.duplex_frontend_max_sessions = orchestrator.session_manager.admission_limit
        return orchestrator

    # ---- deployment facts ----

    @property
    def duplex_capabilities(self) -> DuplexCapabilities:
        if self.plugin is None:
            raise RuntimeError("duplex plugin is not loaded")
        return apply_session_stats_capability(
            apply_action_capture_capability(
                self.plugin.deployment_capabilities(max_sessions=self.duplex_session_config.max_sessions),
                bool(getattr(self.duplex_session_config, "allow_action_capture", True)),
            ),
            bool(getattr(self.duplex_session_config, "collect_stats", False)),
        )

    # ---- session message surface ----

    def _execute_control(
        self,
        message: EngineQueueMessage,
        *,
        control_id: str,
        operation: str,
        session_id: str,
        timeout: float | None,
    ) -> DuplexControlResultMessage:
        try:
            result = self.rpc_client.execute(
                ("duplex", control_id),
                message,
                timeout=timeout,
                timeout_message=f"duplex {operation} timed out for session {session_id}",
                # Block rather than surface a raw queue.Full: the handlers below
                # promise a typed DuplexSessionError, and a momentarily full
                # request queue is backpressure, not a failed control op.
                block_on_submit=True,
            )
        except TimeoutError as exc:
            raise DuplexSessionError(str(exc), code="timeout", retryable=True, session_id=session_id) from exc
        except RuntimeError as exc:
            # The RPC router is closed or the orchestrator reported a terminal error.
            raise DuplexSessionError(str(exc), code="engine_error", session_id=session_id) from exc
        if not isinstance(result, DuplexControlResultMessage):
            raise DuplexSessionError(
                f"unexpected duplex control result: {type(result).__name__}",
                code="internal_error",
                session_id=session_id,
            )
        if not result.ok:
            raise DuplexSessionError(
                result.error_message or f"duplex {operation} failed",
                code=result.error_code or "internal_error",
                retryable=result.error_retryable,
                session_id=session_id,
            )
        return result

    def _open_session(
        self,
        session_id: str,
        session_config: DuplexSessionConfig,
        *,
        output_buffer: DuplexOutputBuffer,
        timeout: float | None = _DEFAULT_OPEN_TIMEOUT_S,
        trace_headers: dict[str, str] | None = None,
    ) -> DuplexControlResultMessage:
        control_id = uuid.uuid4().hex
        return self._execute_control(
            OpenDuplexSessionMessage(
                control_id=control_id,
                session_id=session_id,
                session_config=session_config,
                output_buffer=output_buffer,
                trace_headers=capture_trace_headers(trace_headers),
            ),
            control_id=control_id,
            operation="open",
            session_id=session_id,
            timeout=timeout,
        )

    async def open_session_async(
        self,
        session_id: str,
        session_config: DuplexSessionConfig,
        *,
        output_buffer: DuplexOutputBuffer,
        timeout: float | None = _DEFAULT_OPEN_TIMEOUT_S,
    ) -> DuplexControlResultMessage:
        loop = asyncio.get_running_loop()
        trace_headers = capture_trace_headers()
        return await loop.run_in_executor(
            None,
            lambda: self._open_session(
                session_id, session_config, output_buffer=output_buffer, timeout=timeout, trace_headers=trace_headers
            ),
        )

    def _close_session(
        self,
        session_id: str,
        *,
        reason: str = "client_close",
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> DuplexControlResultMessage:
        control_id = uuid.uuid4().hex
        return self._execute_control(
            CloseDuplexSessionMessage(
                control_id=control_id,
                session_id=session_id,
                reason=reason,
            ),
            control_id=control_id,
            operation="close",
            session_id=session_id,
            timeout=timeout,
        )

    async def close_session_async(
        self,
        session_id: str,
        *,
        reason: str = "client_close",
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> DuplexControlResultMessage:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._close_session(session_id, reason=reason, timeout=timeout),
        )

    def collect_terminal_action_records(
        self,
        session_id: str,
        response_id: str | None = None,
        *,
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> DuplexActionRecordSet:
        """Collect a closed session's sealed records from the terminal cache.

        Args:
            session_id: The closed session.
            response_id: Select one response's set; ``None`` takes the most recent.
            timeout: Control-RPC timeout in seconds.

        Returns:
            The sealed ``DuplexActionRecordSet``.

        Raises:
            DuplexSessionError: ``action_capture_not_retained`` when already
                collected or past the terminal cache's deadline.
        """
        control_id = uuid.uuid4().hex
        result = self._execute_control(
            CollectActionRecordsMessage(
                control_id=control_id,
                session_id=session_id,
                response_id=response_id,
            ),
            control_id=control_id,
            operation="collect_action_records",
            session_id=session_id,
            timeout=timeout,
        )
        records = result.action_records
        if not isinstance(records, dict):
            raise DuplexSessionError(
                f"collect_action_records returned no records for {session_id}",
                code="internal_error",
                session_id=session_id,
            )
        return DuplexActionRecordSet.from_wire(records)

    def _resume_session(
        self,
        session_id: str,
        *,
        expected_lease_generation: int,
        control_id: str | None = None,
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> DuplexControlResultMessage:
        # A caller-supplied id makes the resume replayable: the engine answers
        # a repeated id with the generation that resume produced.
        control_id = control_id or uuid.uuid4().hex
        return self._execute_control(
            ResumeDuplexSessionMessage(
                control_id=control_id,
                session_id=session_id,
                expected_lease_generation=expected_lease_generation,
            ),
            control_id=control_id,
            operation="resume",
            session_id=session_id,
            timeout=timeout,
        )

    async def resume_session_async(
        self,
        session_id: str,
        *,
        expected_lease_generation: int,
        control_id: str | None = None,
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> DuplexControlResultMessage:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._resume_session(
                session_id,
                expected_lease_generation=expected_lease_generation,
                control_id=control_id,
                timeout=timeout,
            ),
        )

    def _touch_session(
        self,
        session_id: str,
        *,
        activity: str,
        expected_lease_generation: int | None = None,
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> DuplexControlResultMessage:
        control_id = uuid.uuid4().hex
        return self._execute_control(
            TouchDuplexSessionMessage(
                control_id=control_id,
                session_id=session_id,
                activity=activity,
                expected_lease_generation=expected_lease_generation,
            ),
            control_id=control_id,
            operation="touch",
            session_id=session_id,
            timeout=timeout,
        )

    async def touch_session_async(
        self,
        session_id: str,
        *,
        activity: str,
        expected_lease_generation: int | None = None,
        timeout: float | None = _DEFAULT_CONTROL_TIMEOUT_S,
    ) -> DuplexControlResultMessage:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._touch_session(
                session_id,
                activity=activity,
                expected_lease_generation=expected_lease_generation,
                timeout=timeout,
            ),
        )

    def _submit_command(self, message: DuplexSessionCommandMessage, *, block: bool = True) -> None:
        """Enqueue a command; propagate nonblocking queue.Full, or map a blocking timeout to backpressure."""
        if not self.is_alive():
            raise DuplexSessionError("engine is not alive", code="engine_dead", session_id=message.session_id)
        try:
            self.request_queue.sync_q.put(message, block=block, timeout=_COMMAND_PUT_TIMEOUT_S if block else None)
        except queue.Full as exc:
            if not block:
                raise
            raise DuplexSessionError(
                "engine request queue is full",
                code="engine_backpressure",
                retryable=True,
                session_id=message.session_id,
            ) from exc

    async def submit_command_async(self, session_id: str, command: DuplexCommand) -> None:
        message = DuplexSessionCommandMessage(session_id=session_id, command=command)
        try:
            self._submit_command(message, block=False)
            return
        except queue.Full:
            # Wait for capacity off the event loop, retaining the existing timeout.
            pass
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._submit_command, message)

    def _submit_fallback_message(self, message: EngineQueueMessage) -> None:
        """Enqueue one API-side fallback lifecycle message with bounded backpressure."""
        session_id = getattr(message, "session_id", None)
        if not isinstance(session_id, str):
            raise DuplexSessionError("fallback message has no session id", code="invalid_argument")
        if not self.is_alive():
            raise DuplexSessionError("engine is not alive", code="engine_dead", session_id=session_id)
        try:
            self.request_queue.sync_q.put(message, timeout=_COMMAND_PUT_TIMEOUT_S)
        except queue.Full as exc:
            raise DuplexSessionError(
                "engine request queue is full",
                code="engine_backpressure",
                retryable=True,
                session_id=session_id,
            ) from exc

    async def submit_fallback_started_async(
        self,
        session_id: str,
        request_id: str,
        response_id: str,
        epoch: int,
    ) -> None:
        loop = asyncio.get_running_loop()
        message = DuplexSessionFallbackStartedMessage(
            session_id=session_id,
            request_id=request_id,
            response_id=response_id,
            epoch=epoch,
        )
        await loop.run_in_executor(None, lambda: self._submit_fallback_message(message))

    async def submit_fallback_output_async(
        self,
        session_id: str,
        request_id: str,
        response_id: str,
        epoch: int,
        output: dict[str, object],
    ) -> None:
        loop = asyncio.get_running_loop()
        message = DuplexSessionFallbackOutputMessage(
            session_id=session_id,
            request_id=request_id,
            response_id=response_id,
            epoch=epoch,
            output=output,
        )
        await loop.run_in_executor(None, lambda: self._submit_fallback_message(message))

    async def submit_fallback_failed_async(
        self,
        session_id: str,
        request_id: str,
        response_id: str,
        epoch: int,
        error: str,
        error_code: str,
    ) -> None:
        loop = asyncio.get_running_loop()
        message = DuplexSessionFallbackFailedMessage(
            session_id=session_id,
            request_id=request_id,
            response_id=response_id,
            epoch=epoch,
            error=error,
            error_code=error_code,
        )
        await loop.run_in_executor(None, lambda: self._submit_fallback_message(message))


__all__ = ["DuplexOmniEngine"]
