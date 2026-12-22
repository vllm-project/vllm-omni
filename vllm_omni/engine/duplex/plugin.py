# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Model plugin contract for full-duplex models.

One ``DuplexModelPlugin`` subclass per model binds what used to be two dotted
paths (the engine ``DuplexRuntimeExtension`` and the serving
``ServingRuntimeAdapter``). Everything runs engine-side now, so the plugin is
loaded once by ``DuplexOmniEngine`` and handed to ``DuplexOrchestrator`` /
``DuplexSessionManager``.
"""

from __future__ import annotations

import asyncio
import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib import import_module
from typing import TYPE_CHECKING

import pybase64 as base64
from vllm.logger import init_logger

from vllm_omni.engine.duplex.config import (
    DEFAULT_IMAGE_HISTORY_MAX_BYTES,
    DEFAULT_IMAGE_HISTORY_MAX_ITEMS,
    DuplexCapabilities,
    DuplexContextViewPolicy,
    DuplexSessionConfig,
)
from vllm_omni.engine.duplex.contracts import (
    DuplexAppendPlan,
    DuplexFence,
    DuplexOutputContext,
    DuplexOutputDecision,
    DuplexToolExchange,
    ToolCallAbandonReason,
    abandoned_tool_call_notice,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_omni.config.omni_config import StageConfigType
    from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig, PipelineConfig
    from vllm_omni.engine.duplex.session.context_ledger import DuplexContextLedger
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
    from vllm_omni.engine.duplex.session.history_calibration import HistoryCalibrationPolicy
    from vllm_omni.engine.duplex.session.history_snapshot import DuplexHistorySnapshot
    from vllm_omni.engine.duplex.session.tool_calls import ToolCallAbandonment, ToolCallOrigin, ToolCallSettlement


logger = init_logger(__name__)


@dataclass(frozen=True)
class DuplexResponseCommit:
    """Settle the runtime and attach tool steps to the same stored answer."""

    runtime_config: dict[str, object]
    tool_exchanges: tuple[DuplexToolExchange, ...]


class DuplexRuntimeConfigError(ValueError):
    """A model plugin rejected client-visible runtime configuration."""

    def __init__(self, message: str, *, code: str = "invalid_duplex_runtime_config") -> None:
        super().__init__(message)
        self.code = code


def validate_session_tools(capabilities: DuplexCapabilities, extra_body: Mapping[str, object]) -> None:
    """Refuse tool settings this model would otherwise silently ignore.

    It is not part of ``validate_client_extra_body``, which plugins override
    and which does not see the top-level ``tools`` of a ``session.update``.
    """
    tools = extra_body.get("realtime_tools")
    if not tools:
        return
    if capabilities.tool_mode == "none":
        raise DuplexRuntimeConfigError("This duplex model does not support tools", code="tools_unsupported")
    max_tools = capabilities.max_tools
    if max_tools is not None and isinstance(tools, list | tuple) and len(tools) > max_tools:
        raise DuplexRuntimeConfigError(
            f"This duplex model supports at most {max_tools} tools per session",
            code="too_many_tools",
        )
    tool_choice = extra_body.get("realtime_tool_choice")
    if tool_choice not in (None, "auto"):
        raise DuplexRuntimeConfigError(
            "Duplex sessions only support tool_choice auto",
            code="unsupported_tool_choice",
        )


class DuplexInputCapacityError(ValueError):
    """Reject an append before submission without ending its Session.

    Plugins raise this only for recoverable admission limits. The append owner
    compensates reservations and its response; ordinary runtime failures keep
    their existing fatal behavior.
    """

    def __init__(self, message: str, *, code: str = "input_capacity_exceeded") -> None:
        super().__init__(message)
        self.code = code


def reject_private_runtime_keys(
    extra_body: object,
    private_runtime_config_keys: frozenset[str],
    *,
    message: str,
    error_cls: type[DuplexRuntimeConfigError] = DuplexRuntimeConfigError,
) -> None:
    """Reject client overrides while preserving each plugin's error contract."""
    if not isinstance(extra_body, dict):
        return
    private_keys = sorted(private_runtime_config_keys.intersection(extra_body))
    if private_keys:
        raise error_cls(message + ", ".join(private_keys))


def reject_changed_runtime_value(
    new_value: object,
    current_value: object,
    *,
    message: str,
    code: str,
    error_cls: type[DuplexRuntimeConfigError] = DuplexRuntimeConfigError,
) -> None:
    if new_value != current_value:
        raise error_cls(message, code=code)


class PcmAppendReservation(ABC):
    operation_id: str
    payload: dict[str, object] | None

    @property
    @abstractmethod
    def active(self) -> bool: ...

    @property
    @abstractmethod
    def byte_count(self) -> int: ...

    @abstractmethod
    def commit(self) -> None: ...

    @abstractmethod
    def rollback(self) -> None: ...


class PcmAppendBuffer(ABC):
    def joint_frame_bytes(self, frames: object) -> int:
        """Bytes retained alongside PCM that must not advance the audio clock."""
        return 0

    @property
    @abstractmethod
    def pending_byte_count(self) -> int: ...

    @abstractmethod
    def clear(self) -> None: ...

    @abstractmethod
    def clear_force_listen(self) -> None: ...

    @abstractmethod
    def has_pending(self) -> bool: ...

    def has_ready_unit(self, *, chunk_period_ms: int) -> bool:
        """Whether buffered input can precede a text response's continuation.

        Buffers that distinguish incomplete media from ready units may override
        this; otherwise every pending input keeps priority over generated silence.
        """
        return self.has_pending()

    @abstractmethod
    def has_reserved(self) -> bool: ...

    @abstractmethod
    def prepare_append(
        self,
        payload: dict[str, object],
        *,
        operation_id: str,
        chunk_period_ms: int,
        allow_emit: bool,
    ) -> PcmAppendReservation | None: ...

    def discard_item_tail(self, byte_count: int) -> int:
        """Drop unsubmitted PCM from a cancelled item without touching earlier audio or active reservations."""
        return 0

    def prepare_retry(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation | None:
        """Reserve one complete rolled-back native frame before replaying another packet."""
        return None

    def can_commit_observation(self) -> bool:
        """Whether a non-speech commit may consume the pending input."""
        return True

    def prepare_observation(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation:
        """Reserve an independent camera turn. Most buffers have a single pending turn."""
        return self.prepare_commit(operation_id=operation_id, chunk_period_ms=chunk_period_ms)

    def prepare_commit_prefix(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation | None:
        """Reserve one non-terminal unit that must precede a turn commit.

        Models with a single terminal payload need no prefix. The runner submits
        each prefix in wire order before reserving and acknowledging the commit.
        """
        return None

    def retains_separate_vision_units(self) -> bool:
        """Whether an already-committed camera unit must stay ahead of the next commit.

        Streaming models replay each frame group as its own listen-only prefix.
        A single-terminal model combines its frames with the next terminal:
        replaying it as a non-final prefix is not a legal append.
        """
        return False

    @abstractmethod
    def prepare_commit(
        self,
        *,
        operation_id: str,
        chunk_period_ms: int,
    ) -> PcmAppendReservation: ...

    @abstractmethod
    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None: ...

    def prepare_backlog(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation | None:
        """Reserve one more complete buffered media unit, leaving partial PCM.

        After an append emitted its unit, an input-clocked session calls this
        until it returns ``None``, so an append longer than one unit submits
        every whole unit it completed and is acknowledged after all of them.
        Text appends also drain these units first, preserving media/text order.
        Default: ``None`` (one unit per append; the rest waits for later
        appends).
        """
        del operation_id, chunk_period_ms
        return None


class DuplexModelSessionState(ABC):
    """Model-owned per-session state; owned by the session runner (one per session)."""

    audio_buffer: PcmAppendBuffer
    input_since_commit: bool
    speech_since_commit: bool
    context_locked: bool
    committed_audio_payload: dict[str, object] | None
    committed_audio_operation_id: str | None
    committed_audio_reserved_bytes: int
    committed_audio_consume_started: bool
    deferred_response_create: bool
    deferred_precreate_response: bool
    # Response id of a response precreated by an explicit response.create
    # (vs engine-owned auto responses). The model channel uses it to tag the
    # response's first silence unit so the model can open the assistant turn
    # even when the previous turn's turn-ended latch is still set.
    explicit_response_create_id: str | None
    continuation_owner_id: str | None
    continuation_units: int
    pending_silence_task: asyncio.Task[bool] | None
    pending_silence_owner_id: str | None
    # Deadline-aligned silence continuation state: the monotonic submission
    # time of the most recent native input unit and the next silence
    # continuation deadline. A real (non-silence) input resets the chain.
    last_native_submit_monotonic: float | None
    silence_deadline_monotonic: float | None

    @abstractmethod
    def retain_committed_audio(
        self,
        payload: dict[str, object],
        *,
        operation_id: str | None,
        reserved_bytes: int = 0,
    ) -> None: ...

    def mark_committed_audio_consume_started(self) -> None:
        if self.committed_audio_payload is not None:
            self.committed_audio_consume_started = True

    def mergeable_committed_audio(self) -> dict[str, object] | None:
        if self.committed_audio_payload is None or self.committed_audio_consume_started:
            return None
        return self.committed_audio_payload

    @abstractmethod
    def clear_committed_audio(self) -> int: ...

    @abstractmethod
    def clear_continuation(self) -> None: ...


@dataclass(slots=True)
class DefaultDuplexModelSessionState(DuplexModelSessionState):
    """Framework-owned flag anatomy, implemented once.

    The flag set above is the session runner's contract with the model (commit
    retention, deferred response/creates, silence-continuation bookkeeping); it
    is identical for every lockstep or frame-locked model, so a plugin only
    supplies its input packetizer as ``audio_buffer``.
    """

    audio_buffer: PcmAppendBuffer
    input_since_commit: bool = False
    speech_since_commit: bool = False
    context_locked: bool = False
    committed_audio_payload: dict[str, object] | None = None
    committed_audio_operation_id: str | None = None
    committed_audio_reserved_bytes: int = 0
    #: True once an append task has begun submitting this retained PCM. Later
    #: commits must not ``merge_audio_payloads`` with it (weather merge/dup).
    committed_audio_consume_started: bool = False
    deferred_response_create: bool = False
    deferred_precreate_response: bool = False
    # See the field comment on DuplexModelSessionState above.
    explicit_response_create_id: str | None = None
    continuation_owner_id: str | None = None
    continuation_units: int = 0
    pending_silence_task: asyncio.Task[bool] | None = None
    pending_silence_owner_id: str | None = None
    # Deadline-aligned silence continuation state: the monotonic submission
    # time of the most recent native input unit and the next silence
    # continuation deadline. A real (non-silence) input resets the chain.
    last_native_submit_monotonic: float | None = None
    silence_deadline_monotonic: float | None = None
    # Listen-only units peeled off a commit that had to wait for the active
    # response. Promotion submits these before the retained terminal payload.
    # Parallel to the payloads: bytes still charged against the session until
    # that prefix is submitted or the retained turn is discarded. A moved
    # retained payload contributes 0 here; its charge stays on
    # ``committed_audio_reserved_bytes``.
    commit_prefix_payloads: list[dict[str, object]] = field(default_factory=list)
    commit_prefix_reserved_bytes: list[int] = field(default_factory=list)

    def retain_committed_audio(
        self,
        payload: dict[str, object],
        *,
        operation_id: str | None,
        reserved_bytes: int = 0,
    ) -> None:
        self.committed_audio_payload = payload
        self.committed_audio_operation_id = operation_id
        self.committed_audio_reserved_bytes += max(0, int(reserved_bytes))
        self.committed_audio_consume_started = False

    def mark_committed_audio_consume_started(self) -> None:
        if self.committed_audio_payload is not None:
            self.committed_audio_consume_started = True

    def mergeable_committed_audio(self) -> dict[str, object] | None:
        """Retained PCM safe to concatenate into a newer commit.

        Once an append has started consuming the retain, merging would splice
        an already-submitted utterance into the next turn (merged ASR +
        duplicate aura2tts).
        """
        if self.committed_audio_payload is None or self.committed_audio_consume_started:
            return None
        return self.committed_audio_payload

    def clear_committed_audio(self) -> int:
        reserved_bytes = self.committed_audio_reserved_bytes + sum(self.commit_prefix_reserved_bytes)
        self.committed_audio_payload = None
        self.committed_audio_operation_id = None
        self.committed_audio_reserved_bytes = 0
        self.committed_audio_consume_started = False
        self.deferred_response_create = False
        self.deferred_precreate_response = False
        self.commit_prefix_payloads.clear()
        self.commit_prefix_reserved_bytes.clear()
        return reserved_bytes

    def clear_continuation(self) -> None:
        self.continuation_owner_id = None
        self.continuation_units = 0
        self.pending_silence_task = None
        self.pending_silence_owner_id = None
        self.last_native_submit_monotonic = None
        self.silence_deadline_monotonic = None


@dataclass(frozen=True, slots=True)
class DuplexDataPlaneContext:
    """Session state the runner hands a data plane to project one stage output."""

    epoch: int = 0
    turn_id: int = 0
    active_response_turn_id: int | None = None
    active_response_id: str | None = None
    auto_responds: bool = False
    response_format: str = "wav"
    speed: float | None = None
    modalities: tuple[str, ...] = ()
    # Producer turn captured at interception, when available (Stage0).
    model_turn_id: int | None = None


@dataclass(frozen=True, slots=True)
class DuplexUnitDecision:
    """How a plugin decision taken at a stage segment end affects the model unit (input-clocked sessions)."""

    #: Reported in ``input_audio_buffer.processed.units[].decision`` (e.g. ``"listen"``).
    label: str
    #: False when the decision is a side channel and the unit still produces
    #: final-stage output (the unit then completes through ``unit_output_complete``).
    ends_unit: bool = True


@dataclass(frozen=True, slots=True)
class DuplexUnitOutputs:
    """What the engine knows about the oldest model unit still producing final-stage output."""

    #: 0-based index of the unit among all units of the session (the order they were
    #: created in): a stable key, not a position in the output stream (units that
    #: never reached Stage 0, or whose epoch was cancelled, have indices too).
    index: int
    #: Whether the stage just before the final stage reported its segment end for this unit.
    upstream_segment_finished: bool
    #: Whether this unit's final-stage segment end arrived: the final stage's segment ends go,
    #: in order, to the speaking units that reach the final stage (held until that unit speaks),
    #: even while an older unit still waits for its upstream segment end. With a stage between
    #: Stage 0 and the final stage, an end is credited to a unit only once the stage before the
    #: final stage reported that unit's segment end, since a decision there can still end the unit.
    final_segment_finished: bool
    #: Session epoch the unit was submitted in (a cancel starts a new one).
    epoch: int = 0
    #: 1-based position of the unit among the Stage-0 submissions its epoch accepted
    #: (the n-th Stage-0 segment end of the epoch decided it), counting units whose
    #: decision ended them; units that never reached Stage 0 take none.
    ordinal: int = 0


class DuplexDataPlane(ABC):
    """Projects raw stage outputs of one model into internal duplex events."""

    def final_stage0_is_listen(self, output: object) -> bool:
        """Read a final Stage0 unit's listen outcome before projecting it on the session mailbox."""
        return False

    @abstractmethod
    def begin_request(self, request_id: str) -> None: ...

    @abstractmethod
    def is_terminal(self, request_id: str | None) -> bool: ...

    @abstractmethod
    def mark_terminal(self, request_id: str) -> None: ...

    @abstractmethod
    def close_stream(self, request_id: str) -> None: ...

    @abstractmethod
    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None: ...

    @abstractmethod
    def project(self, result: object, *, context: object | None = None) -> Iterable[dict[str, object]]: ...


EncodeAudio = Callable[[object, int, str, float | None], str | None]


@dataclass(frozen=True, slots=True)
class PartialStageForward:
    """One downstream update the orchestrator should submit.

    ``close_only`` is a final update with no new sentence. ``output`` is the
    model-built payload; the orchestrator does not interpret its text.

    ``queue_close_after`` means this chunk still has text, but Stage1 has
    finished and an earlier sentence is already in flight. The text must be
    submitted resumable. A non-resumable submit is an end sentinel
    (``StreamingUpdate.from_request`` returns None) and aborts that sentence.

    ``source_stage_id`` is the stage the orchestrator forwards *from*
    (``_forward_to_next_stage`` always goes to source + 1). ``None`` means
    the producing stage that just emitted ``output``. A Talker-park follow-up
    must name the thinker stage; forwarding from Talker would hit Code2Wav.
    """

    output: object
    is_final_update: bool
    close_only: bool = False
    queue_close_after: bool = False
    source_stage_id: int | None = None
    target_stage_id: int | None = None


def duplex_text_history(conversation: Iterable[Mapping[str, object]]) -> tuple[tuple[str, str], ...]:
    """Snapshot committed text without retaining images or audio payloads."""
    entries = []
    for message in conversation:
        content = message.get("content")
        if isinstance(content, list):
            texts = []
            has_audio_transcript = False
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    texts.append(str(part.get("text", "")))
                elif part.get("type") == "audio_url" and isinstance(part.get("transcript"), str):
                    texts.append(part["transcript"])
                    has_audio_transcript = True
            transcript = message.get("transcript")
            if not has_audio_transcript and isinstance(transcript, str):
                texts.append(transcript)
            text = "\n".join(texts)
        else:
            text = content if isinstance(content, str) else ""
        entries.append((str(message.get("role", "")), text))
    return tuple(entries)


def duplex_history_digest(history: tuple[tuple[str, str], ...]) -> str:
    return hashlib.sha256(repr(history).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DuplexAuxiliaryPolicy:
    """Model-owned work identity and eligibility for the single auxiliary slot.

    ``source_key`` must remain unchanged when unrelated input is appended so
    that observation traffic cannot reset retries for the same failed work.
    ``allow_during_response`` permits queueing alongside ordinary responses;
    pending or active user interactions still take priority. An explicit
    ``after_interaction_stage`` permits work on that stage once the bound user
    request has finished there, while later stages continue the response.
    """

    source_key: Hashable
    allow_during_response: bool = False
    after_interaction_stage: int | None = None


@dataclass(frozen=True)
class DuplexAuxiliaryRequest:
    """One private, non-resumable request ending at its selected stage.

    The committed prefix identifies the evidence used by the model policy.
    Later conversation can append while that prefix remains unchanged.
    """

    stage_id: int
    prompt: dict[str, object]
    sampling_params: object
    history_length: int
    history_digest: str
    timeout_s: float = 30.0
    model_source: object | None = None
    retry_delays_s: tuple[float, ...] = ()
    # Continue at this interval after the short retry budget is exhausted.
    retry_cooldown_s: float | None = None


class DuplexModelPlugin(ABC):
    """Everything vLLM-Omni needs to know about one full-duplex model.

    Engine policy (sampling params, append planning, output decisions) and
    session policy (capabilities, runtime configuration, per-session state,
    data-plane projection) live on the same object so a mismatch between the
    two halves is impossible by construction.
    """

    #: Diffusion stages keep one streaming request open and take each append as an interaction on it.
    uses_diffusion_stream = False
    prepares_conditions = False
    drain_audio_on_close = False

    def on_condition_result(self, state: DuplexModelSessionState, result: dict) -> bool:
        """Apply a preparation acknowledgement and report whether to recheck buffered media."""
        return False

    def history_calibrator(self, runtime_config: DuplexSessionRuntimeConfig) -> HistoryCalibrationPolicy | None:
        """Optional original-text offset policy, shared per plugin.

        The framework retains requested audio, enforces deadlines and owns history writes.
        The default preserves existing playback marks for all other models.
        """
        return None

    projects_intermediate_outputs: bool = False
    supports_auxiliary_requests: bool = False
    refresh_auxiliary_policy_while_running: bool = True
    #: Whether sessions of this model may set ``extra_body.clock == "input"``;
    #: otherwise such a session is refused (``input_clock_unsupported``).
    #: MiniCPM-o 4.5 opts in. A plugin opts in once ``unit_decision`` /
    #: ``unit_output_complete`` match its real unit boundaries, and only if
    #: Stage 0 ends every accepted submission with exactly one segment end, in
    #: submission order, with the unit's decision taken on that segment-ending
    #: output: the n-th Stage-0 segment end of an epoch decides the n-th
    #: accepted unit. An extra or missing segment end (e.g. a prefill-only
    #: append that ends no segment) shifts the epoch's later units onto the
    #: wrong segment ends: an acknowledgement may then arrive before its unit's
    #: output, or wait for the timeouts, until the next cancel starts a new
    #: epoch; the timeouts keep acknowledgements coming but do not resynchronise.
    #: Paths that submit to Stage 0 for something other than a model unit break
    #: that count too, so a plugin that routes committed input through an input
    #: transcription request, or resumes the model on a tool result, does not
    #: opt in until those submissions are accounted for. Likewise a submission
    #: no client input makes (the remainder of a split committed input, a held
    #: listen-only prefix, an item command's internal payload) is created after
    #: its input's acknowledgement was fixed and is reported with the next
    #: client input; a plugin that relies on those paths does not opt in yet.
    supports_input_clock: bool = False
    input_audio_channels: int = 1
    input_clock_input_modalities: frozenset[str] | None = None
    plugin_id: str = ""
    private_runtime_config_keys: frozenset[str] = frozenset()
    #: Reasons this model can show a notice for. The notice goes through the
    #: model's own ``runtime_config_for_function_output``.
    abandoned_tool_call_reasons: frozenset[ToolCallAbandonReason] = frozenset()
    #: Samples per silence unit the runner appends to keep a model turn going.
    silence_continuation_samples: int = 16000
    #: Sample rate of that unit: the runner submits it through ``plan_append``
    #: exactly like client audio, so it must be a unit the model accepts.
    silence_continuation_sample_rate_hz: int = 16000
    auto_response_max_continuation_units: int | None = None
    data_plane: DuplexDataPlane
    _pipeline_config: PipelineConfig | None = None

    def __init__(self, encode_audio: EncodeAudio) -> None:
        # Constructor-only: concrete plugins hand the encoder to their data plane.
        del encode_audio

    def configure_pipeline(self, pipeline_config: PipelineConfig) -> None:
        """Bind model policy to the resolved deployment topology before admission."""
        self._pipeline_config = pipeline_config

    def configure_resolved_stages(self, stages: Sequence[StageConfigType], *, local_full_pipeline: bool) -> None:
        """Configure model-owned stage options after deployment resolution and before worker startup."""
        del stages, local_full_pipeline

    def deployment_capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        """Resolve model capabilities against the topology bound at startup.

        A single final text stage has no audio output or downstream transport.
        Other topologies retain their plugin's contract, including transcripts
        emitted alongside audio by a final speech stage.
        """
        capabilities = self.capabilities(max_sessions=max_sessions)
        pipeline = self._pipeline_config
        if pipeline is None or len(pipeline.stages) != 1:
            return capabilities
        stage = pipeline.stages[0]
        if stage.final_output and stage.final_output_type == "text":
            return replace(
                capabilities,
                supported_output_modalities=frozenset({"text"}) & capabilities.supported_output_modalities,
                default_output_modalities=("text",),
                supports_playback_ack=False,
                supports_audio_truncate=False,
                supports_stage_connector_handoff=False,
                stage_handoff_transport=None,
            )
        return capabilities

    def configure_async_chunk(self, *, enabled: bool) -> None:
        """Receive the deploy-resolved ``async_chunk`` flag before admission.

        The engine always calls this. Models that do not gate streaming on the
        flag keep this no-op; JoyAI overrides it to switch sentence TTS, Talker
        DELTA parks, and draining.
        """
        del enabled

    def configure_server(self, runtime_config: DuplexSessionRuntimeConfig) -> None:
        """Validate server-owned model options before accepting sessions."""
        if runtime_config.model_custom_options:
            raise DuplexRuntimeConfigError(f"{self.plugin_id} does not support model_custom_options")

    def input_stage_id(self, payload: object) -> int:
        """Select the entry stage for one append before reserving its request."""
        return 0

    def split_transcription_input(self, payload: object) -> tuple[object, dict[str, object] | None]:
        """Separate the next ASR-only input from a batched response input.

        The remaining committed payload resumes after this item's transcript
        has reached conversation history. Models without an ASR entry stage
        consume their input normally.
        """
        return payload, None

    def silence_unit_payload(self) -> dict[str, object]:
        """One silence unit as an append payload (``pcm_f32le`` zeros).

        Used by the runner's turn continuation and by the startup warmup; a
        model whose unit is not plain zero PCM overrides it.
        """
        samples = int(self.silence_continuation_samples)
        return {
            "type": "audio",
            "audio": _silence_pcm_f32le_base64(samples),
            "format": "pcm_f32le",
            "sample_rate_hz": int(self.silence_continuation_sample_rate_hz),
        }

    def interruption_payload(self) -> dict[str, object] | None:
        """An ordered model control unit that stops a reply while retaining its request.

        Opting in requires a projected ``interruption_completed`` result after
        this unit, with the model turn it closed. Other models keep epoch-based
        cancellation. This hook is used only for automatic resumable sessions.
        """
        return None

    def buffers_native_tool_input(self, config: DuplexSessionConfig) -> bool:
        """Opt into ordered audio replay around a native tool's completed reply."""
        del config
        return False

    def native_tool_input_mode(
        self, request_id: str | None, runtime_config: Mapping[str, object], *, pending_calls: bool
    ) -> str:
        """Input-clock policy: input, call JSON, wait for result, or drain reply."""
        del request_id, runtime_config, pending_calls
        return "input"

    def native_tool_input_step_finished(self, metadata: Mapping[str, object]) -> bool:
        """Whether this Stage-0 output acknowledges an eligible native frame."""
        del metadata
        return False

    def native_tool_input_injection_units(self, runtime_config: Mapping[str, object]) -> int:
        """Cumulative accepted result frames, independent of queue retirement."""
        del runtime_config
        return 0

    def fast_path_active(self, request_id: str, output_metadata: Mapping[str, object]) -> bool:
        """Whether this decoded Stage-0 frame opens a back-to-back stretch.

        While it holds, the session appends the model's own silence frame as
        soon as each frame is handled instead of waiting for the client's next
        unit, so a model that emits several tokens per spoken frame (a tool call
        the user never hears) is not paced by the client's 80 ms clock. The
        plugin owns the step budget; the runner does not count these appends
        against the response continuation limit. Default is off.
        """
        del request_id, output_metadata
        return False

    def startup_warmup_turn(self) -> dict[str, object] | None:
        """One spoken warmup append, or None to keep the shared probe.

        The shared video-turn probe sends a short tone plus one frame. A model
        that treats an empty transcript as silence never reaches its later
        stages on that input. Override this with the same fields as an
        ``input_audio_buffer.append`` (base64 ``audio``, ``format``,
        ``sample_rate_hz``, and optionally ``is_speech`` and ``video_frames``)
        plus ``instructions`` when the shared warmup prompt is wrong for the
        model. None leaves the shared probe unchanged.
        """
        return None

    def action_capture_stage_ids(self) -> frozenset[int]:
        """Stages whose per-step segment deliveries carry action-capture payloads.

        With per-session ``action_capture`` on, every unit-bearing (not
        finished) segment delivery of these stages must carry a capture
        payload; one without it is the session-fatal ``action_capture_invalid``.
        A finished delivery closes its segment and carries a payload only when
        its final step sampled a token. Models that never set
        ``supports_action_capture`` keep the empty default. The guarantee is
        per delivery: a model emits one payload per decode step, keyed by the
        model-side ``seq`` and stamped with the unit's counter, and the ledger
        folds a unit's steps into one record; a mid-segment poll without a
        payload surfaces as a missing-payload failure.
        """
        return frozenset()

    # ---- engine policy (was DuplexRuntimeExtension) ----

    @abstractmethod
    def configure_sampling_params(
        self,
        *,
        runtime_config: dict[str, object],
        defaults: tuple[object, ...],
    ) -> tuple[object, ...]: ...

    def prepare_prompt_config(
        self, config: dict[str, object], *, state: DuplexModelSessionState, payload: dict[str, object]
    ) -> dict[str, object]:
        """Add model-owned context before planning an append on the session loop."""
        return config

    async def prepare_auxiliary_request(
        self,
        *,
        history: tuple[tuple[str, str], ...],
        runtime_config: Mapping[str, object],
        state: DuplexModelSessionState,
    ) -> DuplexAuxiliaryRequest | None:
        """Plan bounded background work from committed text; default opt-out."""
        return None

    def on_history_item_deleted(self, *, state: DuplexModelSessionState, item_id: str) -> int:
        """Release idle model input after source deletion; return reserved bytes freed.

        Called synchronously on the Session owner after a user item is removed.
        In-flight input remains owned by its append until that operation settles.
        """
        return 0

    def image_history_limits(self) -> tuple[int, int]:
        """Maximum stored image count and encoded URL bytes in Session records.

        These admission limits are distinct from per-request media limits and
        model-owned compression buffers. Summarization does not delete records.
        """
        return DEFAULT_IMAGE_HISTORY_MAX_ITEMS, DEFAULT_IMAGE_HISTORY_MAX_BYTES

    def restart_input(self, state: DuplexModelSessionState) -> bool:
        """Return whether an epoch change discarded the buffered input."""
        return False

    def plan_condition_update(
        self,
        *,
        state: DuplexModelSessionState,
        fence: DuplexFence,
        instructions: str | None,
        conversation: list,
        request_id: str,
        references_updated: bool,
    ) -> dict[str, object] | None:
        """Optional ordered stage input that consumes no media or input-clock credit.

        ``references_updated`` tells a new reference image from a new prompt, so
        that one never changes the other.
        """
        return None

    def plan_kv_reset(self, *, state: DuplexModelSessionState, fence: DuplexFence) -> dict[str, object] | None:
        """Clear the model history of the running rollout without ending its epoch (``session.kv.reset``).

        Return a control prompt for the stage, or ``None`` if the reset travels
        with the next media unit. Raise ``DuplexRuntimeConfigError`` to refuse;
        the session goes on.
        """
        raise DuplexRuntimeConfigError("This model does not support session.kv.reset", code="kv_reset_unsupported")

    def validate_instructions_update(self, *, state: DuplexModelSessionState, fence: DuplexFence) -> None:
        """Check a change of instructions before adopting the new session config."""
        if state.context_locked:
            raise DuplexRuntimeConfigError(
                "session.update cannot change instructions after the native duplex context is initialized",
                code="instructions_update_unsupported",
            )

    def validate_image_item(
        self, *, state: DuplexModelSessionState, fence: DuplexFence, image_urls: Sequence[str]
    ) -> None:
        """Refuse an image message the model cannot use, before it enters the history.

        Called with every image of one ``conversation.item.create``. Raise
        ``DuplexRuntimeConfigError`` to answer with its code; the session goes on.
        """
        del state, fence, image_urls

    def auxiliary_policy(
        self,
        *,
        state: DuplexModelSessionState,
        history_revision: int,
        history: tuple[dict[str, object], ...],
    ) -> DuplexAuxiliaryPolicy | None:
        """Reconcile model sources and select work without preparing its prompt.

        The runner caches the current conversation view by revision. Plugins
        can invalidate derived state here even when no append follows an edit.
        The default preserves idle-only text consolidation.
        """
        return DuplexAuxiliaryPolicy(source_key=history_revision)

    def auxiliary_source_matches(
        self,
        *,
        request: DuplexAuxiliaryRequest,
        state: DuplexModelSessionState,
        history: tuple[dict[str, object], ...],
    ) -> bool:
        """Validate model evidence before submission and result application."""
        text = duplex_text_history(history)
        return len(text) >= request.history_length and (
            duplex_history_digest(text[: request.history_length]) == request.history_digest
        )

    def auxiliary_preempted_by_input(
        self,
        *,
        payload: Mapping[str, object],
        state: DuplexModelSessionState,
        has_new_user_input: bool,
    ) -> bool:
        """Classify an input as interactive; models may exempt observations.

        ``has_new_user_input`` carries successfully accepted user-item intent
        until its next append, independently of the conversation item counter.
        """
        return True

    def apply_auxiliary_result(
        self, *, request: DuplexAuxiliaryRequest, output: object, state: DuplexModelSessionState
    ) -> bool:
        """Apply a private result after the runner validates its committed prefix."""
        return False

    async def prepare_append_plan(self, **kwargs) -> DuplexAppendPlan:
        """Prepare a plan; plugins may offload expensive work on owned snapshots."""
        return self.plan_append(**kwargs)

    def commit_append_plan(self, request_id: str) -> None:
        """Commit model-owned context after the stage accepts a fenced append."""

    def rollback_append_plan(self, request_id: str) -> None:
        """Discard model-owned changes if a prepared append could not commit."""

    @abstractmethod
    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan: ...

    @abstractmethod
    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, object],
        output: object,
        streaming_context: object | None = None,
    ) -> DuplexOutputDecision | None: ...

    def project_intermediate_output(
        self,
        *,
        stage_id: int,
        output: object,
        context: object,
    ) -> bool:
        """Return True to project this intermediate stage to the client.

        Unlike ``decide_output``, projecting does **not** short-circuit the
        pipeline: the stage output is still forwarded to the next stage.
        Default is off. Orthogonal to ``projects_intermediate_outputs``
        (Qwen3 Stage0); this hook is per-stage.
        """
        del stage_id, output, context
        return False

    def user_transcript(
        self,
        *,
        stage_id: int,
        output: object,
        prompt: object,
        finished: bool,
    ) -> str | None:
        """ASR text to show as the user's words, or None.

        Default models do not surface Stage0. AURA uses this for a spoken
        turn only; vision-follow commits stay off the transcript.
        """
        del stage_id, output, prompt, finished
        return None

    def plan_partial_stage_output(
        self,
        orchestrator: object,
        stage_id: int,
        replica_id: int,
        output: object,
        req_state: object,
    ) -> PartialStageForward | None:
        """Return a Talker update the orchestrator should submit, or None.

        Default models do not split Stage1 text. The orchestrator owns the
        actual ``_forward_to_next_stage`` call, including follow-ups whose
        ``source_stage_id`` is not the producing stage.
        """
        del orchestrator, stage_id, replica_id, output, req_state
        return None

    def partial_stage_followup(self, plan: PartialStageForward, req_state: object) -> PartialStageForward | None:
        """Optional second submit after ``plan`` has already been forwarded.

        Default models have nothing to add. AURA uses this to queue the
        end sentinel only after the last sentence text is already resumable.
        """
        del plan, req_state
        return None

    def commit_model_context(self, *, session_id: str | None, assistant_text: str) -> None:
        """Persist model-context history at a turn boundary. Default is a no-op.

        This is not playback-ACK history. A model that keeps its own prompt
        transcript implements this; the session runner only decides when.
        """
        del session_id, assistant_text

    def release_concurrent_turn_requests(
        self,
        *,
        stage_id: int,
        segment_finished: bool,
        output: object,
        context: object,
        streaming_context: object | None = None,
    ) -> bool:
        """Return True when the next user commit may start while prior TTS drains.

        The plugin chooses when that is safe. The runner must not hard-code a
        stage id. Default off. Unlike barge-in, this path must not cancel the
        old TTS.
        """
        del stage_id, segment_finished, output, context
        return False

    def resumable_downstream_stage_ids(self, *, stage_count: int) -> frozenset[int]:
        """Stages that keep a turn-commit request open across downstream segments."""
        del stage_count
        return frozenset()

    # A resident request can restart its draining stages for each utterance.
    # Opt in when those stages form an independent async-chunk chain.
    isolate_draining_requests: bool = False

    def draining_stage_ids(self, *, stage_count: int) -> frozenset[int]:
        """Output stages that may keep running after the next user turn starts.

        Empty means a concurrent turn does not overlap a previous output
        stage. Shared lifecycle reads this instead of assuming a stage layout.
        """
        del stage_count
        return frozenset()

    def prewarms_downstream_stages(self, request_id: str) -> bool:
        """Whether a new Stage0 request pre-submits its downstream stages.

        In async-chunk mode the orchestrator pre-submits every connector-fed
        stage after Stage0 when the request is first sent. Return False when
        this request can never reach those stages (for example, a turn whose
        response modalities have no audio), so no placeholder is created only
        to be aborted when the turn ends. Called after ``plan_append`` bound
        the request. Default is True.
        """
        del request_id
        return True

    # ---- input-clocked sessions (extra_body.clock == "input") ----

    def unit_decision(
        self,
        *,
        stage_id: int,
        decision: DuplexOutputDecision | None,
        output: object = None,
        context: DuplexOutputContext | None = None,
        runtime_config: Mapping[str, object] | None = None,
    ) -> DuplexUnitDecision | None:
        """Classify a stage segment end for the input clock.

        The input clock tracks every model unit (one Stage-0 submission) until
        all of its output has been emitted, so it can acknowledge the client
        input that caused it. Called when a stage output arrives (so it reads
        the live output at that moment): for a Stage-0 segment end (the one
        output of a submission the clock consults, ``supports_input_clock``),
        and for every output of a later stage before the final one that
        carries a decision or ends a segment (``decision is None`` for a
        segment end without one; ``output`` and ``context`` are that stage
        output). ``runtime_config`` is the
        session's runtime configuration (passed by the engine; the default
        only keeps direct calls short). Decisions taken on the final stage are
        not consulted. Default: no classification without a decision;
        otherwise the label is ``"listen"`` when the decision metadata sets
        ``model_listen`` (the framework key several models' data planes set),
        else the action, and any decision ends the unit (``ends_unit=True``);
        a plugin whose decisions do not all end the unit overrides this. A
        plugin whose stage can end a segment that hands the next stage nothing
        (so the unit would wait for a segment end that never comes) returns a
        decision with ``ends_unit=True`` for it.
        """
        del stage_id, output, context, runtime_config
        if decision is None:
            return None
        metadata = decision.metadata
        if metadata.get("model_listen") is True:
            label = "listen"
        else:
            label = str(getattr(decision.action, "value", decision.action))
        return DuplexUnitDecision(label=label, ends_unit=True)

    def unit_output_complete(
        self,
        *,
        unit: DuplexUnitOutputs,
        final_stage_id: int,
        new_output: object | None,
        new_context: DuplexOutputContext | None,
        state: dict[str, object],
        runtime_config: Mapping[str, object],
    ) -> bool:
        """Input clock: is the final-stage output of ``unit`` (the oldest speaking unit) complete?

        Called after every final-stage output (``new_output`` / ``new_context``,
        credited to ``unit``; a final-stage segment end sets
        ``final_segment_finished`` on the unit it belongs to, which may be a
        later speaking unit), after the segment end of the stage just before
        the final stage, and, once a unit completed, again for the next one
        with no new output (so one output may complete several units). The
        engine only calls it with a speaking unit.

        The engine keeps no output history: a plugin that needs more than the
        flags of ``unit`` keeps it in ``state``, a dict it owns for the current
        epoch: the engine hands it a new, empty one whenever a cancel starts a
        new epoch, since the cancelled epoch's outputs are dropped and its
        units settled. For example, ``state["flagged_unit"] = unit.index``
        when ``new_output`` carries an end-of-unit flag; or, for a final stage
        that emits one frame per Stage-0 submission, a count of the epoch's
        frames compared with ``unit.ordinal`` (not ``unit.index``, which also
        counts units that never reached Stage 0 and those of earlier epochs).
        Output of a later stage that reaches the session before the Stage-0
        segment end that makes its unit speaking (the orchestrator may deliver
        different stages' outputs in either order) is held by the engine and
        handed to the hook, in arrival order, once that unit is speaking.
        ``runtime_config`` is the session's runtime configuration.

        A hook that raises is logged (once per session) and its call counts
        as "not complete": the unit is then settled by the timeouts. The same
        holds for ``unit_decision`` ("no decision").

        Default: the final stage marks one streaming segment end per unit, and
        final-stage outputs of different units do not interleave. A model whose
        final stage streams across unit boundaries must override this. Turns
        never overlap in an input-clocked session (it does not open the
        concurrent-turn gate, ``supports_concurrent_turn_requests``), because
        the clock credits outputs to the speaking units in order; crediting by
        request instead is future work.
        """
        del final_stage_id, new_output, new_context, state, runtime_config
        return unit.final_segment_finished

    # ---- session policy (was ServingRuntimeAdapter) ----

    @abstractmethod
    def create_session_state(self) -> DuplexModelSessionState: ...

    @abstractmethod
    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities: ...

    @property
    def uses_history_context(self) -> bool:
        """Whether this plugin consumes Session snapshots and the context ledger."""
        return False

    def bind_history_context(
        self, *, state: DuplexModelSessionState, snapshot: DuplexHistorySnapshot, ledger: DuplexContextLedger
    ) -> None:
        """Bind current source authority before prompt/planning/result hooks.

        Opt in with ``uses_history_context``. The Session owner calls this
        synchronously after refreshing its ledger, including immediately before
        auxiliary source validation and writeback. Plugins may keep node IDs and
        planning state; published derived messages belong in this ledger.
        Snapshot containers and ledger nodes must be treated as read-only.
        """
        del state, snapshot, ledger

    def context_view_policy(
        self, *, stage_id: int, runtime_config: DuplexSessionRuntimeConfig
    ) -> DuplexContextViewPolicy | None:
        """Opt a stage in to a candidate context view using deployment config.

        ``None`` keeps the verbatim prompt path. Consumers must bind payloads
        and preserve current request media against authoritative ``conversation``;
        a zero-keep policy can drop that media in ``conversation_view`` itself.
        """
        del stage_id, runtime_config
        return None

    def validate_client_extra_body(self, extra_body: object) -> None:
        """Refuse client ``extra_body`` keys the server owns (``private_runtime_config_keys``)."""
        if not isinstance(extra_body, Mapping):
            return
        private_keys = sorted(self.private_runtime_config_keys.intersection(extra_body))
        if private_keys:
            raise DuplexRuntimeConfigError(
                f"{self.plugin_id} runtime configuration is server-owned: " + ", ".join(private_keys)
            )

    @abstractmethod
    async def prepare_runtime_config(
        self, config: DuplexSessionConfig, *, model_config: ModelConfig | None
    ) -> dict[str, object]: ...

    @abstractmethod
    def runtime_config_for_update(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
    ) -> dict[str, object]: ...

    def data_plane_context(
        self,
        *,
        epoch: int,
        turn_id: int,
        active_response_turn_id: int | None,
        active_response_id: str | None,
        auto_responds: bool,
        response_format: str,
        speed: float | None,
        modalities: tuple[str, ...],
    ) -> object:
        """The context handed to ``data_plane.project``; the default is the generic dataclass."""
        return DuplexDataPlaneContext(
            epoch=epoch,
            turn_id=turn_id,
            active_response_turn_id=active_response_turn_id,
            active_response_id=active_response_id,
            auto_responds=auto_responds,
            response_format=response_format,
            speed=speed,
            modalities=modalities,
        )

    def parse_function_call(self, model_result: Mapping[str, object]) -> dict[str, str] | None:
        """Recognize one function call in this model's output, or None.

        The plugin owns recognition. A plugin that does not emit tool calls
        keeps this default. A recognized call is ``{"call_id", "name",
        "arguments"}``. Feeding an accepted result back is
        ``runtime_config_for_function_output``.
        """
        del model_result
        return None

    def function_call_releases_turn(self, model_result: Mapping[str, object]) -> bool:
        """Whether publishing this call finishes a non-resumable turn.

        The function-call branch returns before the normal end-of-turn path.
        A call that still has speech, or a model that emits its own terminal
        event afterwards, must keep the default: releasing here would abort
        that speech. A model whose call has nothing left to speak overrides
        this so the request is free before the client sends the tool result
        and ``response.create``.
        """
        del model_result
        return False

    def runtime_config_for_function_output(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        item: Mapping[str, object],
        *,
        history_len: int | None = None,
    ) -> dict[str, object] | None:
        """Prepare a result candidate without committing plugin bookkeeping.

        The session revalidates epoch and deadline after conversion. Do not
        consume a call's cached metadata here: a candidate can still be refused.
        Terminal bookkeeping belongs in ``on_tool_call_settled``.
        ``item`` is an isolated preparation copy. Its ``name`` and ``arguments``
        come only from the session's immutable call origin, when available;
        client-supplied hints are ignored. Plugins requiring that context must
        refuse missing metadata instead of guessing an association. The public
        acknowledgement still carries the original submitted item.
        Plugins without tools keep the default (no change).
        """
        del config, current, item, history_len
        return None

    def note_published_function_call(
        self,
        runtime_config: Mapping[str, object],
        *,
        call_id: str,
        history_len: int,
        source_id: int | None = None,
    ) -> dict[str, object] | None:
        """Record the source of a published call for later result insertion.

        A non-resumable request with a history snapshot supplies its submitted
        position and source ID. Other calls use the live history at publication.
        """
        del runtime_config, call_id, history_len
        return None

    def prune_tool_followups(
        self, runtime_config: Mapping[str, object], *, history_source_ids: Callable[[], set[int]]
    ) -> Mapping[str, object] | None:
        """Drop obsolete waiting results before a bare response.create, or return None for no change."""
        return None

    def has_pending_tool_followup(self, runtime_config: Mapping[str, object]) -> bool:
        """Whether a bare ``response.create`` should answer an accepted tool result.

        The runner still decides that a text-only turn is legal. This only
        reports that the plugin still has a result it has not yet prompted.
        """
        del runtime_config
        return False

    def extra_prompt_config(self, runtime_config: Mapping[str, object]) -> Mapping[str, object]:
        """Runtime entries this model's prompt preparation reads. Default: none."""
        del runtime_config
        return {}

    def runtime_patch_for_submitted_prompt(self, prompt: dict[str, object]) -> Mapping[str, object] | None:
        """Pop plugin-private prompt keys and return the runtime patch to store.

        The session applies the patch only after the stage accepts the append.
        A failed submit leaves the runtime unchanged. The default prompt has
        no private keys.
        """
        del prompt
        return None

    def bind_inflight_response(
        self,
        runtime_config: Mapping[str, object],
        *,
        response_id: str | None,
    ) -> dict[str, object] | None:
        """Remember which response owns a just-submitted tool follow-up.

        The default has no inflight tool state. A plugin that does returns a
        runtime patch naming ``response_id``; ``None`` leaves the runtime as it
        is.
        """
        del runtime_config, response_id
        return None

    def runtime_config_after_response(
        self,
        runtime_config: Mapping[str, object],
        *,
        committed: bool,
        awaiting_playback: bool = False,
        response_id: str | None = None,
        release_owner: bool = False,
    ) -> dict[str, object] | DuplexResponseCommit | None:
        """Adjust runtime after a response ends.

        ``committed`` is false when the response was cancelled or failed before
        its text was stored. ``awaiting_playback`` means audio was produced and
        a later playback ACK may still store that text. ``release_owner`` lets
        the next response take the pair after a failure or a tool-only step
        with no possible playback commit. Return ``DuplexResponseCommit`` to
        record tool steps alongside a stored answer. The default keeps the
        runtime unchanged.
        """
        del runtime_config, committed, awaiting_playback, response_id, release_owner
        return None

    def on_tool_call_settled(self, settlement: ToolCallSettlement) -> None:
        """Finalize only the named call's cached metadata after its decision.

        A terminal notification may outlive its origin epoch. This cleanup must
        not change model input, runtime config or continuation state. The
        separate recovery hook is fenced against superseded epochs.
        """
        del settlement

    def on_tool_calls_closed(self, origins: tuple[ToolCallOrigin, ...]) -> None:
        """Dispose cached metadata for this session's calls, including pending.

        Close can overtake queued terminal notifications. Cleanup must be
        idempotent because some calls have already been finalized individually.
        This does not perform model recovery or change another session's state.
        """
        del origins

    def runtime_config_for_abandoned_tool_call(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        abandonment: ToolCallAbandonment,
        *,
        history_len: int,
    ) -> dict[str, object] | None:
        """Tell the model one call is over, in this model's own format.

        Called for a timed-out or cancelled call still in the current epoch,
        and for a repeat the session refused to expose (``suppressed``, which
        has no ledger record). For a reason in ``abandoned_tool_call_reasons``,
        the fixed ``abandoned_tool_call_notice`` goes through the model's own
        result path, as if the client had returned it; it never carries client
        text. A refusal on that path skips the notice, because the session
        already refuses a repeat of the call. So a suppressed repeat can be the
        first notice the model gets for an epoch-cancelled call.

        Cached metadata cleanup belongs in ``on_tool_call_settled`` and runs
        even if an epoch changed. Returning ``None`` requests no change; it is
        not an acknowledgement that the worker consumed anything. Any other
        exception closes the session: the owner cannot safely retry partial
        model/bookkeeping effects. Accepted calls never enter this hook.
        """
        if abandonment.reason not in self.abandoned_tool_call_reasons:
            return None
        origin = abandonment.origin
        item: dict[str, object] = {
            "type": "function_call_output",
            "call_id": origin.call_id,
            "output": abandoned_tool_call_notice(abandonment.reason),
        }
        if origin.name is not None:
            item["name"] = origin.name
        if origin.arguments is not None:
            item["arguments"] = origin.arguments
        try:
            return self.runtime_config_for_function_output(config, current, item, history_len=history_len)
        except DuplexRuntimeConfigError as exc:
            logger.warning("Skipping the notice for abandoned function call %s: %s", origin.call_id, exc)
            return None

    def runtime_config_after_model_output(
        self,
        current: Mapping[str, object],
        output_metadata: Mapping[str, object],
    ) -> dict[str, object] | None:
        """Return a runtime-config patch after a model output is observed.

        Plugins may use model-owned output metadata to retire server-side
        runtime state that has been consumed by the worker. The default keeps
        the framework unaware of model-specific metadata.
        """
        del current, output_metadata
        return None

    def retire_pending_function_output(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
    ) -> dict[str, object] | None:
        """Answer what a cancelled epoch does to an accepted-but-unconsumed result.

        A ``function_call_output`` is accepted into the runtime config, and a
        frame-locked model may only pick it up on a later frame. When the epoch
        advances (a cancel or barge-in), that queued frame belongs to the
        generation that was just cancelled and must not be spoken in the next
        one. Plugins with a queued function channel override this; the default
        keeps nothing queued and returns ``None`` (no change).

        A history-spliced pair is a different owner. Qwen puts that pair back
        through ``runtime_config_after_response`` when the response is cancelled
        or cleared before its text is stored, and a later ``response.create``
        may answer it in the new epoch. This hook does not drop that pair.
        The epoch bump still cancels pending ledger calls.

        Returning a config must not reset a monotonic cursor the worker keys
        its "already consumed" watermark on -- only the queue itself is retired.

        Raising is a fail-closed answer, not a soft error: the framework cannot
        verify a runtime is clean on its own, so a plugin that cannot retire its
        queue ends the session rather than let the cancelled generation's result
        be spoken in the new epoch.
        """
        del config, current
        return None


def settle_response_runtime(
    plugin: object,
    session: DuplexEngineSession,
    *,
    committed: bool,
    awaiting_playback: bool = False,
    response_id: str | None = None,
    release_owner: bool = False,
) -> None:
    """Let the plugin keep or drop response-scoped runtime after ``end_response``.

    ``runtime_config_after_response`` is optional. A plugin object that does
    not implement it, or implements something that is not callable, is left
    unchanged.
    """
    runtime = getattr(session, "runtime_config", None)
    replace = getattr(session, "replace_runtime_config", None)
    hook = getattr(plugin, "runtime_config_after_response", None)
    if not isinstance(runtime, Mapping) or not callable(replace) or not callable(hook):
        return
    updated = hook(
        runtime,
        committed=committed,
        awaiting_playback=awaiting_playback,
        response_id=response_id,
        release_owner=release_owner,
    )
    if isinstance(updated, DuplexResponseCommit):
        if not committed or response_id is None:
            raise ValueError("Tool history requires a committed response")
        session.commit_response_tools(response_id, updated.tool_exchanges)
        updated = updated.runtime_config
    if updated is not None:
        replace(updated)


def load_duplex_plugin(path: str, encode_audio: EncodeAudio) -> DuplexModelPlugin:
    module_name, separator, attribute_name = path.rpartition(".")
    if not separator:
        raise ValueError(f"Invalid duplex plugin path: {path!r}")
    plugin_type = getattr(import_module(module_name), attribute_name)
    plugin = plugin_type(encode_audio)
    if not isinstance(plugin, DuplexModelPlugin):
        raise TypeError(f"{path!r} is not a DuplexModelPlugin")
    if not plugin.plugin_id:
        raise TypeError("Duplex plugin must declare plugin_id")
    if not isinstance(getattr(plugin, "data_plane", None), DuplexDataPlane):
        raise TypeError("Duplex plugin must declare a DuplexDataPlane as data_plane")
    return plugin


def validate_duplex_plugin_sampling(plugin: DuplexModelPlugin, *, sampling_defaults: tuple[object, ...]) -> None:
    """Fail fast when the plugin cannot produce one sampling parameter per stage."""
    configured = plugin.configure_sampling_params(runtime_config={}, defaults=sampling_defaults)
    if not isinstance(configured, tuple):
        raise TypeError("Duplex plugin must return sampling parameters as a tuple")
    if len(configured) != len(sampling_defaults):
        raise ValueError("Duplex plugin must return one sampling parameter per stage")
    for stage_id, (value, default) in enumerate(zip(configured, sampling_defaults, strict=True)):
        if default is not None and not isinstance(value, type(default)):
            raise TypeError(
                "Duplex plugin sampling parameter type mismatch "
                f"for stage {stage_id}: expected {type(default).__name__}, got {type(value).__name__}"
            )


def validate_duplex_replica_policy(
    plugin: DuplexModelPlugin,
    runtime_config: DuplexSessionRuntimeConfig,
) -> None:
    """Validate plugin sharing capability before workers start.

    DuplexReplicaPlacement validates group topology against the actual pools.
    """
    if runtime_config.replica_policy == "legacy":
        return
    cap = runtime_config.max_sessions_per_replica
    assert cap is not None
    # This capability depends on the requested capacity for some plugins; the
    # global admission limit does not describe sharing within a single replica.
    if cap > 1 and not plugin.capabilities(max_sessions=cap).supports_multi_session_same_replica:
        raise ValueError("This duplex plugin does not support sharing a replica; set max_sessions_per_replica to 1")


@lru_cache(maxsize=8)
def _silence_pcm_f32le_base64(samples: int) -> str:
    return base64.b64encode(bytes(max(0, samples) * 4)).decode("ascii")


def payload_turn_id(payload: object) -> int | None:
    if not isinstance(payload, Mapping):
        return None
    return coerce_int(payload.get("duplex_turn_id", payload.get("model_turn_id")))


def coerce_int(value: object) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float | str | bytes | bytearray):
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return None
    return None


__all__ = [
    "DefaultDuplexModelSessionState",
    "DuplexDataPlane",
    "DuplexDataPlaneContext",
    "DuplexUnitDecision",
    "DuplexUnitOutputs",
    "DuplexModelPlugin",
    "DuplexModelSessionState",
    "DuplexResponseCommit",
    "DuplexRuntimeConfigError",
    "EncodeAudio",
    "PcmAppendBuffer",
    "PcmAppendReservation",
    "coerce_int",
    "load_duplex_plugin",
    "payload_turn_id",
    "reject_changed_runtime_value",
    "settle_response_runtime",
    "validate_duplex_plugin_sampling",
    "validate_duplex_replica_policy",
]
