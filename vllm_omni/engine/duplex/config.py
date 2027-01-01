# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Session configuration, capabilities and value types of the duplex session model.

These classes are the typed half of the public contract: ``DuplexOmni``
accepts a ``DuplexSessionConfig`` (or the equivalent OpenAI Realtime
``session`` object via :meth:`DuplexSessionConfig.from_realtime`) and reports
``DuplexCapabilities``. They used to live in ``entrypoints/duplex/protocol.py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, cast

# Preserve the original Session input_image admission limits for plugins that
# do not override them. These bound stored data URLs, not per-request tokens.
DEFAULT_IMAGE_HISTORY_MAX_ITEMS = 8
DEFAULT_IMAGE_HISTORY_MAX_BYTES = 4 * 1024 * 1024


def _normalized_voice(value: object) -> str | None:
    """Return the canonical form used to decide whether a voice update is a change.

    A blank string and ``None`` both mean "no voice"; treating them as
    different values would reject a client's null clear for a blank voice.
    """
    if value is None:
        return None
    normalized = str(value).strip().lower()
    return normalized or None


class DuplexConfigError(ValueError):
    """A Realtime session/response object was rejected while mapping it onto the duplex config."""

    def __init__(self, message: str, *, code: str = "bad_event", param: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.param = param


def _output_modalities(payload: Mapping[str, object]) -> tuple[str, ...] | None:
    """Preserve omission and validate both spellings before applying defaults."""
    resolved: tuple[str, ...] | None = None
    for name in ("modalities", "output_modalities"):
        if name not in payload:
            continue
        value = payload[name]
        if (
            not isinstance(value, list | tuple)
            or not value
            or any(not isinstance(item, str) or item.lower() not in {"text", "audio"} for item in value)
        ):
            raise DuplexConfigError("Output modalities must be a nonempty list of text and/or audio", param=name)
        current = tuple(item.lower() for item in value)
        if len(set(current)) != len(current):
            raise DuplexConfigError("Output modalities must not contain duplicates", param=name)
        if resolved is not None and set(resolved) != set(current):
            raise DuplexConfigError("modalities and output_modalities disagree", param=name)
        resolved = current
    return resolved


def _session_action_capture(value: object) -> bool:
    """A JSON boolean; an explicit null is rejected like any other non-boolean."""
    if not isinstance(value, bool):
        raise DuplexConfigError(
            "action_capture must be a boolean", code="invalid_action_capture", param="action_capture"
        )
    return value


def _session_top_p(value: object) -> float | None:
    """``top_p`` in ``(0, 1]``; ``None`` keeps the model default."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0.0 < value <= 1.0:
        raise DuplexConfigError(f"top_p must be a number in (0, 1], got {value!r}", code="invalid_top_p", param="top_p")
    return float(value)


def _session_top_k(value: object) -> int | None:
    """A positive integer ``top_k``; ``None`` keeps the model default."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DuplexConfigError(f"top_k must be a positive integer, got {value!r}", code="invalid_top_k", param="top_k")
    return value


class DuplexOverlapPolicy(str, Enum):
    LISTEN_ONLY = "listen_only"
    BARGE_IN_ON_SPEECH = "barge_in_on_speech"
    TURN_CONTROLLER = "turn_controller"


class DuplexPlaybackCommitPolicy(str, Enum):
    COMMIT_ALL_ON_DONE = "commit_all_on_done"
    ACK_ONLY = "ack_only"


class DuplexSessionState(str, Enum):
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"


class DuplexTurnState(str, Enum):
    IDLE = "idle"
    USER_SPEAKING = "user_speaking"
    EAGER_DRAFTING = "eager_drafting"
    USER_COMMITTED = "user_committed"
    ASSISTANT_GENERATING = "assistant_generating"
    ASSISTANT_PLAYING = "assistant_playing"
    BARGE_IN = "barge_in"


class DuplexTurnEventType(str, Enum):
    USER_STARTED = "user_started"
    EAGER_END = "eager_end"
    USER_RESUMED = "user_resumed"
    USER_COMMITTED = "user_committed"
    BACKCHANNEL = "backchannel"
    THIRD_PARTY = "third_party"
    ASSISTANT_STARTED = "assistant_started"
    ASSISTANT_DONE = "assistant_done"
    BARGE_IN = "barge_in"
    PLAYBACK_ACK = "playback_ack"
    TIMEOUT = "timeout"
    CLOSE = "close"


@dataclass
class DuplexCapabilities:
    """Runtime/model capabilities exposed by the duplex serving protocol.

    These are intentionally explicit so the serving layer does not assume all
    duplex models support the same input append, rollback, or turn policy.
    ``supports_core_kv_lease`` is reserved for scheduler-owned KV lifecycle;
    model-owned decoder/TTS state must use ``supports_model_internal_state``.
    ``supports_core_resumable_request`` means the scheduler can resume the
    same request id across streaming updates, but it is not a KV lease by
    itself. Realtime support means this endpoint can speak the native Realtime
    event schema for the supported audio duplex paths while keeping model- or
    scheduler-specific limits explicit in the capability payload.
    """

    supports_session_adapter: bool = True
    supported_output_modalities: frozenset[str] = field(default_factory=lambda: frozenset({"text", "audio"}))
    default_output_modalities: tuple[str, ...] = ("text", "audio")
    supports_model_native_turn_policy: bool = False
    supports_external_turn_signal: bool = True
    supports_client_commit: bool = True
    #: Native input units carry their committed item id back when consumed.
    supports_input_processing_ack: bool = field(default=False, kw_only=True)
    supports_barge_in: bool = True
    supports_playback_ack: bool = True
    supports_input_append: bool = False
    supports_replace_latest_chunk: bool = True
    supports_reencode_context: bool = True
    supports_rollback_to_checkpoint: bool = False
    supports_turn_commit_only: bool = True
    supports_kv_lease: bool = False
    supports_core_kv_lease: bool = False
    supports_model_internal_state: bool = False
    supports_stage_resumption: bool = False
    supports_scheduler_native_append: bool = False
    supports_core_resumable_request: bool = False
    # Prior assistant TTS may keep draining while a new user commit is admitted.
    # Not barge-in (which aborts prior TTS).
    supports_concurrent_turn_requests: bool = False
    #: Input modality contract. Defaults match audio-primary duplex (e.g. MiniCPM):
    #: audio required, video optional when attached to an audio unit.
    required_input_modalities: frozenset[str] = field(default_factory=lambda: frozenset({"audio"}))
    optional_input_modalities: frozenset[str] = field(default_factory=lambda: frozenset({"video"}))
    #: AURA sticky-camera: a detector-classified silent mic chunk that happens
    #: to carry a JPEG is echo, not an observation. JoyAI idle camera keeps those
    #: frames. Default off so only models that opt in drop them.
    drops_vad_silence_with_video: bool = False
    supports_stage_connector_handoff: bool = False
    supports_independent_io_streams: bool = False
    supports_realtime_endpoint: bool = False
    supports_multi_session: bool = False
    supports_multi_session_same_replica: bool = False
    supports_session_lease: bool = False
    supports_session_resume: bool = False
    session_admission_mode: str = "serving_managed"
    supports_audio_truncate: bool = False
    #: ``none`` refuses ``tools``; ``declared`` takes client tools; ``delegate_only``
    #: takes only the model's own delegate function.
    tool_mode: str = "none"
    #: What turns an accepted result into model output: ``client_response_create``,
    #: ``automatic``, ``next_observation``, or ``none`` without tools.
    function_call_output_continuation: str = "none"
    #: Most tools one session may declare; ``None`` means no model limit.
    max_tools: int | None = 0
    #: A committed input is a user turn, so it can lift a repeat-call block.
    clears_function_call_block_on_user_commit: bool = False
    #: Whether this model can serve ``/v1/chat/completions`` on a duplex
    #: session. That needs one thing the protocol cannot assume: the model
    #: honours ``DuplexSessionConfig.initial_user_text``, so a turn can be
    #: seeded from text. A model-native model decides to speak from the audio
    #: it hears, and silence is its signal *not* to take a turn, so without
    #: seeding a text prompt has no representation and the turn never
    #: completes. ``text_turn_priming_units`` is how many silence units such a
    #: seeded turn must be given to generate on -- it still speaks per unit.
    supports_image_input: bool = False
    supports_text_only_turn: bool = False
    supports_chat_completions: bool = False
    text_turn_priming_units: int = 0
    requires_model_runner_kv: bool = False
    requires_native_stage_role: bool = False
    adapter_patterns: list[str] = field(default_factory=lambda: ["chunk_group_append"])
    signal_sources: list[str] = field(default_factory=lambda: ["client_event", "server_policy", "model_native"])
    stage_handoff_transport: str | None = None
    chunk_period_ms: int | None = 1000
    target_barge_in_latency_ms: int | None = 1000
    #: The deployment collects per-turn stage work and answers ``session.stats.get``
    #: (RFC #8325). Set by the engine from ``duplex_session.collect_stats``, never by
    #: a plugin; see :func:`apply_session_stats_capability`.
    supports_session_stats: bool = False
    #: Plugin-declared: the sampler can emit per-action records with
    #: pre-truncation joint logprobs (compose via :func:`apply_action_capture_capability`).
    supports_action_capture: bool = False

    @property
    def emits_audio(self) -> bool:
        """Whether the bound deployment can generate audio output."""
        return "audio" in self.supported_output_modalities

    def as_dict(self) -> dict[str, object]:
        return {
            "supported_output_modalities": sorted(self.supported_output_modalities),
            "default_output_modalities": list(self.default_output_modalities),
            "supports_session_adapter": self.supports_session_adapter,
            "supports_model_native_turn_policy": self.supports_model_native_turn_policy,
            "supports_external_turn_signal": self.supports_external_turn_signal,
            "supports_client_commit": self.supports_client_commit,
            "supports_input_processing_ack": self.supports_input_processing_ack,
            "supports_barge_in": self.supports_barge_in,
            "supports_playback_ack": self.supports_playback_ack,
            "supports_input_append": self.supports_input_append,
            "supports_replace_latest_chunk": self.supports_replace_latest_chunk,
            "supports_reencode_context": self.supports_reencode_context,
            "supports_rollback_to_checkpoint": self.supports_rollback_to_checkpoint,
            "supports_turn_commit_only": self.supports_turn_commit_only,
            "supports_kv_lease": self.supports_kv_lease,
            "supports_core_kv_lease": self.supports_core_kv_lease,
            "supports_model_internal_state": self.supports_model_internal_state,
            "supports_stage_resumption": self.supports_stage_resumption,
            "supports_scheduler_native_append": self.supports_scheduler_native_append,
            "supports_core_resumable_request": self.supports_core_resumable_request,
            "supports_concurrent_turn_requests": self.supports_concurrent_turn_requests,
            "required_input_modalities": sorted(self.required_input_modalities),
            "optional_input_modalities": sorted(self.optional_input_modalities),
            "drops_vad_silence_with_video": self.drops_vad_silence_with_video,
            "supports_stage_connector_handoff": self.supports_stage_connector_handoff,
            "supports_independent_io_streams": self.supports_independent_io_streams,
            "supports_realtime_endpoint": self.supports_realtime_endpoint,
            "supports_multi_session": self.supports_multi_session,
            "supports_multi_session_same_replica": self.supports_multi_session_same_replica,
            "supports_session_lease": self.supports_session_lease,
            "supports_session_resume": self.supports_session_resume,
            "session_admission_mode": self.session_admission_mode,
            "supports_audio_truncate": self.supports_audio_truncate,
            "tool_mode": self.tool_mode,
            "function_call_output_continuation": self.function_call_output_continuation,
            "max_tools": self.max_tools,
            "clears_function_call_block_on_user_commit": self.clears_function_call_block_on_user_commit,
            "supports_image_input": self.supports_image_input,
            "supports_text_only_turn": self.supports_text_only_turn,
            "requires_model_runner_kv": self.requires_model_runner_kv,
            "requires_native_stage_role": self.requires_native_stage_role,
            "implementation_level": (
                "model_native_duplex" if self.supports_model_native_turn_policy else "turn_based_duplex"
            ),
            "adapter_patterns": self.adapter_patterns,
            "input_modes": ["append_audio_chunk"] + (["append_text"] if self.accepts_input_modality("text") else []),
            "signal_sources": self.signal_sources,
            "stage_handoff_transport": self.stage_handoff_transport,
            "chunk_period_ms": self.chunk_period_ms,
            "target_barge_in_latency_ms": self.target_barge_in_latency_ms,
            "supports_session_stats": self.supports_session_stats,
            "supports_action_capture": self.supports_action_capture,
        }

    def accepts_input_modality(self, modality: str) -> bool:
        return modality in self.required_input_modalities or modality in self.optional_input_modalities

    def resolve_output_modalities(self, modalities: list[str] | None) -> list[str]:
        requested = _output_modalities({"modalities": modalities}) if modalities is not None else None
        resolved = requested if requested is not None else self.default_output_modalities
        unsupported = set(resolved) - self.supported_output_modalities
        if unsupported:
            raise DuplexConfigError(
                f"Deployment does not support output modalities: {', '.join(sorted(unsupported))}",
                code="unsupported_output_modality",
                param="modalities",
            )
        return list(resolved)

    def allows_video_without_audio(self) -> bool:
        """Whether video without speech/audio is legal turn content (AURA video-compulsory)."""
        return self.accepts_input_modality("video") and "audio" not in self.required_input_modalities

    def allows_video_observation(self, *, has_audio: bool, vad_classified: bool) -> bool:
        """Whether frames on a non-speech append count as an observation."""
        return self.allows_video_without_audio() and not (
            has_audio and vad_classified and self.drops_vad_silence_with_video
        )

    def validate_append_modalities(self, *, has_audio: bool, has_video: bool) -> str | None:
        """Return an error message when the append modalities violate this contract."""
        if not has_audio and not has_video:
            return "input_audio_buffer.append requires audio and/or video_frames"
        if has_audio and not self.accepts_input_modality("audio"):
            return "This duplex model does not accept audio input"
        if has_video and not self.accepts_input_modality("video"):
            return "This duplex model does not accept video_frames"
        if "audio" in self.required_input_modalities and not has_audio:
            return "This duplex model requires audio on input_audio_buffer.append"
        if "video" in self.required_input_modalities and not has_video:
            return "This duplex model requires video_frames on input_audio_buffer.append"
        if has_video and not has_audio and not self.allows_video_without_audio():
            return "This duplex model requires audio; video-only append is not allowed"
        return None


@dataclass(frozen=True)
class DuplexContextViewPolicy:
    """A stage's opt-in to the L1 history view.

    User messages before the Nth most recent user run (consecutive user
    messages) render without audio and image parts. With N == 0, every user
    run is eligible, including unanswered input. This is a candidate context
    view: consumers must preserve current request media from authoritative
    ``conversation`` and bind payloads there, rather than directly formatting
    the entire view as a complete prompt.
    """

    keep_media_user_turns: int

    def __post_init__(self) -> None:
        value = self.keep_media_user_turns
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("keep_media_user_turns must be an integer >= 0")


def apply_session_stats_capability(capabilities: DuplexCapabilities, collect_stats: bool) -> DuplexCapabilities:
    """Advertise ``supports_session_stats`` exactly when the deployment collects stats.

    The plugin builds its capabilities without seeing the deploy flag, so every
    caller of ``plugin.capabilities()`` passes the result through here; the
    advertised value and the runner's check then cannot disagree.
    """
    if capabilities.supports_session_stats == bool(collect_stats):
        return capabilities
    return replace(capabilities, supports_session_stats=bool(collect_stats))


def apply_action_capture_capability(capabilities: DuplexCapabilities, allow_action_capture: bool) -> DuplexCapabilities:
    """Advertise ``supports_action_capture`` only when plugin AND deployment allow
    it; the gate is a veto (default true) — the opt-in is the session knob."""
    if capabilities.supports_action_capture and not allow_action_capture:
        return replace(capabilities, supports_action_capture=False)
    return capabilities


@dataclass
class DuplexPlaybackCursor:
    generated_ms: int = 0
    sent_ms: int = 0
    played_ms: int = 0
    committed_ms: int = 0
    text_requires_complete_audio: bool = False
    audio_complete: bool = False

    def acknowledge(self, played_ms: int, committed_ms: int | None = None) -> None:
        self.played_ms = max(self.played_ms, max(0, int(played_ms)))
        if committed_ms is None:
            committed_ms = self.played_ms
        self.committed_ms = max(self.committed_ms, max(0, int(committed_ms)))

    def truncate_committed(self, committed_ms: int) -> None:
        self.committed_ms = max(0, min(max(self.sent_ms, self.generated_ms), int(committed_ms)))

    def as_dict(self) -> dict[str, int]:
        return {
            "generated_ms": self.generated_ms,
            "sent_ms": self.sent_ms,
            "played_ms": self.played_ms,
            "committed_ms": self.committed_ms,
        }

    def snapshot(self) -> DuplexPlaybackView:
        return DuplexPlaybackView(
            **self.as_dict(),
            text_requires_complete_audio=self.text_requires_complete_audio,
            audio_complete=self.audio_complete,
        )


@dataclass(frozen=True, slots=True)
class DuplexPlaybackView:
    generated_ms: int = 0
    sent_ms: int = 0
    played_ms: int = 0
    committed_ms: int = 0
    text_requires_complete_audio: bool = False
    audio_complete: bool = False

    def as_dict(self) -> dict[str, int]:
        return {
            "generated_ms": self.generated_ms,
            "sent_ms": self.sent_ms,
            "played_ms": self.played_ms,
            "committed_ms": self.committed_ms,
        }


#: ``extra_body`` key of the optional session-wide tool-result deadline. It sits
#: in ``extra_body`` rather than in a typed field because a session's
#: server-side behaviour switches (``auto_response``, ``realtime_tools``,
#: ``realtime_turn_detection``) already travel there, and because the key is set
#: once when the session opens -- see :meth:`DuplexSessionConfig.apply_realtime_update`.
TOOL_RESULT_TIMEOUT_KEY = "tool_result_timeout_s"


def resolve_tool_result_timeout_s(extra_body: Mapping[str, object] | None) -> float | None:
    """Read the optional tool-result deadline in seconds; ``None`` disables it.

    Rejects ``bool`` (``True`` is an ``int`` in Python and would otherwise read
    as a one-second deadline), non-finite and non-positive values: the deadline
    only ever makes a pending call *unanswerable*, so an accidental value must
    not be able to silently expire every call of a session.
    """
    if not extra_body:
        return None
    value = extra_body.get(TOOL_RESULT_TIMEOUT_KEY)
    if value is None:
        return None
    try:
        timeout = float(value) if isinstance(value, int | float) and not isinstance(value, bool) else math.nan
    except OverflowError:
        timeout = math.nan
    if not math.isfinite(timeout) or timeout <= 0:
        raise DuplexConfigError(
            f"tool_result_timeout_s must be a finite positive number of seconds, got {value!r}",
            code="invalid_tool_result_timeout",
            param=TOOL_RESULT_TIMEOUT_KEY,
        )
    return timeout


SILENCE_CONTINUATION_MAX_LEAD_UNITS_KEY = "silence_continuation_max_lead_units"
DEFAULT_SILENCE_CONTINUATION_MAX_LEAD_UNITS = 2


def resolve_silence_continuation_max_lead_units(extra_body: Mapping[str, object] | None) -> int | None:
    if not extra_body:
        return None
    value = extra_body.get(SILENCE_CONTINUATION_MAX_LEAD_UNITS_KEY)
    if value is None:
        return None
    if value is False:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DuplexConfigError(
            f"{SILENCE_CONTINUATION_MAX_LEAD_UNITS_KEY} must be a non-negative integer or false, got {value!r}",
            code="invalid_silence_continuation_max_lead_units",
            param=SILENCE_CONTINUATION_MAX_LEAD_UNITS_KEY,
        )
    return int(value)


#: ``extra_body`` keys of the tool-call policies. Like the deadline above, they
#: are set when the session opens, because pending calls were made under them.
FUNCTION_CALL_RETRY_POLICY_KEY = "function_call_retry_policy"
FUNCTION_CALL_INTERRUPT_POLICY_KEY = "function_call_interrupt_policy"
_FUNCTION_CALL_POLICIES: dict[str, tuple[str, ...]] = {
    FUNCTION_CALL_RETRY_POLICY_KEY: ("user_turn", "never"),
    FUNCTION_CALL_INTERRUPT_POLICY_KEY: ("cancel", "keep"),
}


def resolve_function_call_policy(extra_body: Mapping[str, object] | None, key: str) -> str:
    """Read one tool-call policy; the first listed value is its default."""
    allowed = _FUNCTION_CALL_POLICIES[key]
    value = extra_body.get(key) if extra_body else None
    if value is None:
        return allowed[0]
    if value not in allowed:
        raise DuplexConfigError(
            f"{key} must be one of {', '.join(allowed)}, got {value!r}",
            code="invalid_function_call_policy",
            param=key,
        )
    return str(value)


def effective_function_call_retry_policy(
    capabilities: DuplexCapabilities, extra_body: Mapping[str, object] | None
) -> str:
    """The retry policy this session actually applies.

    ``user_turn`` needs a user-turn boundary. A model without one keeps a block
    for the session, whatever was requested.
    """
    policy = resolve_function_call_policy(extra_body, FUNCTION_CALL_RETRY_POLICY_KEY)
    return policy if capabilities.clears_function_call_block_on_user_commit else "never"


def validate_function_call_policies(extra_body: Mapping[str, object] | None) -> None:
    for key in _FUNCTION_CALL_POLICIES:
        resolve_function_call_policy(extra_body, key)


#: ``extra_body`` key and value that make a session input-clocked (``session/input_clock.py``).
INPUT_CLOCK_KEY = "clock"
INPUT_CLOCK_VALUE = "input"


def input_clocked(extra_body: object) -> bool:
    """Whether a session's ``extra_body`` opts into the input clock (``clock: "input"``)."""
    return isinstance(extra_body, Mapping) and extra_body.get(INPUT_CLOCK_KEY) == INPUT_CLOCK_VALUE


def apply_input_clock_capabilities(
    capabilities: DuplexCapabilities, extra_body: object, *, input_modalities: frozenset[str] | None = None
) -> DuplexCapabilities:
    """The capabilities of an input-clocked session: no overlapping turns, and only the model's clocked modalities.

    The clock credits outputs to the model units in order, so the runner keeps
    the concurrent-turn gate shut in such a session and a commit during a
    response waits for it (the deferred-turn path). The session's advertised
    capabilities say so (no ``supports_concurrent_turn_requests``), instead of
    repeating the model's flag. ``input_modalities``
    (``DuplexModelPlugin.input_clock_input_modalities``) keeps only those input
    modalities: the modality check then refuses the others
    (``invalid_input_modality``), and the client sees it in the capabilities.
    """
    if not input_clocked(extra_body):
        return capabilities
    if capabilities.supports_concurrent_turn_requests:
        capabilities = replace(capabilities, supports_concurrent_turn_requests=False)
    if input_modalities is not None:
        required = capabilities.required_input_modalities & input_modalities
        optional = capabilities.optional_input_modalities & input_modalities
        if "video" in optional and "audio" in optional:
            if isinstance(extra_body, Mapping) and extra_body.get("auto_response") is True:
                required = required | {"audio"}
                optional = optional - {"audio"}
            else:
                # A manual commit can flush several units in one submission.
                optional = optional - {"video"}
        capabilities = replace(
            capabilities,
            required_input_modalities=required,
            optional_input_modalities=optional,
        )
    return capabilities


@dataclass
class DuplexSessionConfig:
    model: str | None = None
    # Defaults are deployment facts, resolved by session admission before model work.
    modalities: list[str] | None = None
    instructions: str | None = None
    #: Text the session treats as the user's opening turn. A caller that cannot
    #: reach the model by speech (an HTTP request, a batch job) puts its prompt
    #: here; ``supports_text_only_turn`` says whether the model can answer it.
    initial_user_text: str | None = None
    voice: str | None = None
    ref_audio: str | None = None
    response_format: str = "wav"
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    #: Record per-step policy payloads with pre-truncation joint logprobs;
    #: set when the session opens and immutable afterwards.
    action_capture: bool = False
    #: Seeds the per-request generators; the derived effective seed rides each record.
    seed: int | None = None
    speed: float | None = None
    use_tts_template: bool = True
    idle_timeout_s: float = 300.0
    overlap_policy: str = DuplexOverlapPolicy.LISTEN_ONLY.value
    overlap_short_ack_ms: int = 700
    overlap_barge_in_ms: int = 1200
    overlap_silence_rms: float = 0.003
    playback_commit_policy: str = DuplexPlaybackCommitPolicy.COMMIT_ALL_ON_DONE.value
    watermarking: bool = True
    extra_body: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A caller that builds the config directly (the Python API, a test) is
        # validated here; the Realtime path assigns ``extra_body`` after
        # construction and re-validates in ``from_event``.
        resolve_tool_result_timeout_s(self.extra_body)
        resolve_silence_continuation_max_lead_units(self.extra_body)
        validate_function_call_policies(self.extra_body)

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            **({"modalities": list(self.modalities)} if self.modalities is not None else {}),
            "instructions": self.instructions,
            "initial_user_text": self.initial_user_text,
            "voice": self.voice,
            "ref_audio": self.ref_audio,
            "response_format": self.response_format,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_tokens": self.max_tokens,
            "action_capture": self.action_capture,
            "seed": self.seed,
            "speed": self.speed,
            "use_tts_template": self.use_tts_template,
            "idle_timeout_s": self.idle_timeout_s,
            "overlap_policy": self.overlap_policy,
            "overlap_short_ack_ms": self.overlap_short_ack_ms,
            "overlap_barge_in_ms": self.overlap_barge_in_ms,
            "overlap_silence_rms": self.overlap_silence_rms,
            "playback_commit_policy": self.playback_commit_policy,
            "watermarking": self.watermarking,
            "extra_body": dict(self.extra_body),
        }

    def normalized(self) -> DuplexSessionConfig:
        """Apply the clamps / defaults ``from_event`` applies to a wire object (typed configs skip them)."""
        return DuplexSessionConfig.from_event({"session": self.as_dict()})

    @property
    def resolved_modalities(self) -> list[str]:
        """Output modalities after admission; ``None`` means the deployment default is not applied yet."""
        if self.modalities is None:
            raise RuntimeError("output modalities are unresolved; apply with_output_capabilities() first")
        return self.modalities

    def with_output_capabilities(self, capabilities: DuplexCapabilities) -> DuplexSessionConfig:
        modalities = capabilities.resolve_output_modalities(self.modalities)
        if not capabilities.emits_audio:
            for name, unsupported in (
                ("voice", bool(_normalized_voice(self.voice))),
                ("speed", self.speed not in (None, 1)),
            ):
                if unsupported:
                    raise DuplexConfigError(f"{name} requires audio output", code="unsupported_parameter", param=name)
        return replace(self, modalities=modalities)

    @classmethod
    def from_event(cls, event: dict[str, object]) -> DuplexSessionConfig:
        payload = event.get("session")
        if isinstance(payload, dict):
            source = payload
        else:
            source = event

        config = cls()
        if isinstance(source.get("model"), str):
            config.model = source["model"]
        if isinstance(source.get("instructions"), str):
            config.instructions = source["instructions"]
        if isinstance(source.get("initial_user_text"), str):
            config.initial_user_text = source["initial_user_text"]
        if isinstance(source.get("voice"), str):
            config.voice = source["voice"]
        if isinstance(source.get("ref_audio"), str):
            config.ref_audio = source["ref_audio"]
        if isinstance(source.get("response_format"), str):
            config.response_format = source["response_format"]
        if isinstance(source.get("use_tts_template"), bool):
            config.use_tts_template = bool(source["use_tts_template"])
        if isinstance(source.get("temperature"), int | float):
            config.temperature = float(source["temperature"])
        if "top_p" in source:
            config.top_p = _session_top_p(source["top_p"])
        if "top_k" in source:
            config.top_k = _session_top_k(source["top_k"])
        if isinstance(source.get("max_tokens"), int):
            config.max_tokens = int(source["max_tokens"])
        if "action_capture" in source:
            config.action_capture = _session_action_capture(source["action_capture"])
        seed = source.get("seed")
        if isinstance(seed, bool) or (seed is not None and not isinstance(seed, int)):
            raise DuplexConfigError("session seed must be an integer or null", code="invalid_seed", param="seed")
        if "seed" in source:
            config.seed = seed
        if isinstance(source.get("speed"), int | float):
            config.speed = float(source["speed"])
        if isinstance(source.get("idle_timeout_s"), int | float):
            config.idle_timeout_s = float(source["idle_timeout_s"])
        if isinstance(source.get("overlap_policy"), str):
            config.overlap_policy = cls._normalize_overlap_policy(source["overlap_policy"])
        if isinstance(source.get("overlap_short_ack_ms"), int | float):
            config.overlap_short_ack_ms = max(0, int(source["overlap_short_ack_ms"]))
        if isinstance(source.get("overlap_barge_in_ms"), int | float):
            config.overlap_barge_in_ms = max(0, int(source["overlap_barge_in_ms"]))
        if isinstance(source.get("overlap_silence_rms"), int | float):
            config.overlap_silence_rms = max(0.0, float(source["overlap_silence_rms"]))
        if isinstance(source.get("playback_commit_policy"), str):
            config.playback_commit_policy = cls._normalize_playback_commit_policy(source["playback_commit_policy"])
        if isinstance(source.get("watermarking"), bool):
            config.watermarking = source["watermarking"]
        modalities = _output_modalities(source)
        config.modalities = list(modalities) if modalities is not None else None
        if isinstance(source.get("extra_body"), dict):
            config.extra_body = dict(source["extra_body"])
            extra = config.extra_body
            overlap_policy = extra.get("overlap_policy")
            if isinstance(overlap_policy, str):
                config.overlap_policy = cls._normalize_overlap_policy(overlap_policy)
            short_ack_ms = extra.get("overlap_short_ack_ms")
            if isinstance(short_ack_ms, int | float):
                config.overlap_short_ack_ms = max(0, int(short_ack_ms))
            barge_in_ms = extra.get("overlap_barge_in_ms")
            if isinstance(barge_in_ms, int | float):
                config.overlap_barge_in_ms = max(0, int(barge_in_ms))
            silence_rms = extra.get("overlap_silence_rms")
            if isinstance(silence_rms, int | float):
                config.overlap_silence_rms = max(0.0, float(silence_rms))
            playback_commit_policy = extra.get("playback_commit_policy")
            if isinstance(playback_commit_policy, str):
                config.playback_commit_policy = cls._normalize_playback_commit_policy(playback_commit_policy)
        resolve_tool_result_timeout_s(config.extra_body)
        resolve_silence_continuation_max_lead_units(config.extra_body)
        validate_function_call_policies(config.extra_body)
        return config

    @classmethod
    def from_realtime(
        cls,
        session_payload: Mapping[str, object],
        *,
        model: str | None = None,
    ) -> DuplexSessionConfig:
        """Build a config from an OpenAI Realtime ``session`` object (session.update / open_session).

        Applies the wire defaults, validates audio formats and turn detection
        (raising :class:`DuplexConfigError` with the same codes the Realtime
        translator used), fills ``turn_detection`` defaults / derives
        ``overlap_policy``, and stores the Realtime-only fields under the
        ``realtime_*`` keys of ``extra_body`` exactly like the old
        ``_session_create_from_realtime``.
        """
        from vllm_omni.engine.duplex.realtime_commands import (
            DUPLEX_REALTIME_CAPABILITIES,
            duplex_response_format,
        )
        from vllm_omni.engine.duplex.turn_detection import normalize_turn_detection_session_payload
        from vllm_omni.protocol.duplex import (
            RealtimeInputDefaults,
            input_audio_transcription_config,
            json_safe_realtime_payload,
            realtime_max_output_tokens,
            realtime_overlap_fields,
            validate_session_payload,
        )

        payload: dict[str, object] = dict(session_payload)
        # One session check for every consumer (ENTRY-INV-002): the same
        # capability object ``translate_realtime_command`` uses, so a session
        # object is accepted or refused identically whichever door it came in.
        rejection = validate_session_payload(payload, capabilities=DUPLEX_REALTIME_CAPABILITIES)
        if rejection is not None:
            raise DuplexConfigError(rejection.message, code=rejection.code, param=rejection.param)
        normalize_turn_detection_session_payload(payload)
        defaults = RealtimeInputDefaults().with_session_payload(payload)
        payload.update(realtime_overlap_fields(payload))

        audio_config = payload.get("audio")
        audio_input = audio_config.get("input") if isinstance(audio_config, dict) else None
        audio_output = audio_config.get("output") if isinstance(audio_config, dict) else None
        extra_body_payload = payload.get("extra_body")
        extra_body: dict[str, object] = dict(extra_body_payload) if isinstance(extra_body_payload, dict) else {}
        if TOOL_RESULT_TIMEOUT_KEY in payload:
            # Accepted at the top level like ``idle_timeout_s``; an invalid value
            # is rejected by ``resolve_tool_result_timeout_s``, never ignored.
            extra_body[TOOL_RESULT_TIMEOUT_KEY] = payload[TOOL_RESULT_TIMEOUT_KEY]
        extra_body["realtime_session_payload"] = json_safe_realtime_payload(payload)
        if isinstance(payload.get("tools"), list):
            extra_body["realtime_tools"] = payload["tools"]
        if isinstance(payload.get("tool_choice"), str | dict):
            extra_body["realtime_tool_choice"] = payload["tool_choice"]
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            extra_body["realtime_metadata"] = dict(metadata)
        include = payload.get("include")
        if isinstance(include, list):
            extra_body["realtime_include"] = list(include)
        prompt = payload.get("prompt")
        if isinstance(prompt, dict):
            extra_body["realtime_prompt"] = dict(prompt)
        transcription = input_audio_transcription_config(payload)
        if isinstance(transcription, dict):
            extra_body["realtime_input_audio_transcription"] = dict(transcription)
        noise_reduction = payload.get("input_audio_noise_reduction")
        if isinstance(noise_reduction, dict):
            extra_body["realtime_input_audio_noise_reduction"] = dict(noise_reduction)
        audio_noise_reduction = audio_input.get("noise_reduction") if isinstance(audio_input, dict) else None
        if isinstance(audio_noise_reduction, dict):
            extra_body["realtime_input_audio_noise_reduction"] = dict(audio_noise_reduction)
        if isinstance(audio_config, dict):
            extra_body["realtime_audio"] = dict(audio_config)
        else:
            extra_body.pop("realtime_audio", None)
        if isinstance(payload.get("tracing"), str | dict):
            extra_body["realtime_tracing"] = payload["tracing"]
        if isinstance(payload.get("turn_detection"), dict):
            extra_body["realtime_turn_detection"] = dict(cast("Mapping[str, object]", payload["turn_detection"]))
        elif "turn_detection" in payload and payload.get("turn_detection") is None:
            extra_body["realtime_turn_detection"] = None
        extra_body["realtime_output_audio_format"] = defaults.output_audio_format
        voice = payload.get("voice")
        if not isinstance(voice, str) and isinstance(audio_output, dict):
            voice = audio_output.get("voice")
        speed = payload.get("speed")
        if not isinstance(speed, int | float) and isinstance(audio_output, dict):
            speed = audio_output.get("speed")
        resolved_model = payload.get("model") if isinstance(payload.get("model"), str) else model
        session: dict[str, object] = {
            "model": resolved_model,
            **({"modalities": list(modalities)} if (modalities := _output_modalities(payload)) is not None else {}),
            "instructions": payload.get("instructions"),
            # Not a Realtime field, but a session one: a client that cannot
            # reach the model by speech seeds its opening turn here. Without
            # this a websocket client could only use the older
            # ``extra_body.duplex_initial_user_text`` spelling.
            "initial_user_text": payload.get("initial_user_text"),
            "voice": voice,
            "ref_audio": payload.get("ref_audio"),
            "response_format": duplex_response_format(defaults.output_audio_format),
            "temperature": payload.get("temperature"),
            **({"top_p": payload["top_p"]} if "top_p" in payload else {}),
            **({"top_k": payload["top_k"]} if "top_k" in payload else {}),
            "max_tokens": realtime_max_output_tokens(
                payload.get("max_response_output_tokens")
                or payload.get("max_output_tokens")
                or payload.get("max_tokens")
            ),
            **({"action_capture": payload["action_capture"]} if "action_capture" in payload else {}),
            **({"seed": payload["seed"]} if "seed" in payload else {}),
            "speed": speed,
            "idle_timeout_s": payload.get("idle_timeout_s") or 300.0,
            "watermarking": payload.get("watermarking"),
            **realtime_overlap_fields(payload),
            "extra_body": extra_body,
        }
        return cls.from_event({"session": session})

    def apply_realtime_update(
        self,
        patch: Mapping[str, object],
        *,
        session_id: str | None = None,
        audio_started: bool = False,
    ) -> None:
        """Apply a Realtime ``session.update`` patch in place.

        Raises :class:`DuplexConfigError` (``code`` in ``model_update_unsupported``,
        ``voice_update_after_audio_unsupported``, ``ref_audio_update_unsupported``,
        ``watermarking_update_unsupported``, ``action_capture_update_unsupported``)
        when the patch changes something a live session cannot change.
        ``audio_started`` is ``playback.generated_ms > 0 or playback.sent_ms > 0``.
        """
        from vllm_omni.engine.duplex.realtime_commands import duplex_response_format
        from vllm_omni.protocol.duplex import (
            REALTIME_OUTPUT_AUDIO_FORMATS,
            input_audio_transcription_config,
            json_safe_realtime_payload,
            parse_realtime_audio_format,
            realtime_audio_format_object,
            realtime_max_output_tokens,
            resolve_g711_switch,
        )

        # Any: the patch is read with ``isinstance(payload.get(...))`` guards and consumed
        # through ``payload[...]``; typing the values ``object`` would need a cast per read.
        payload: dict[str, Any] = dict(patch)
        modalities = _output_modalities(payload)
        model = payload.get("model")
        audio_config = payload.get("audio")
        audio_input = audio_config.get("input") if isinstance(audio_config, dict) else None
        audio_output = audio_config.get("output") if isinstance(audio_config, dict) else None
        voice = payload.get("voice")
        # An explicit ``voice`` — string or null, at the top level or nested in
        # ``audio.output`` — requests a voice change. Clearing matters as much as
        # setting once downstream stages key behavior off the voice. Realtime
        # clients resend the whole session object, so an echo of the current
        # value is not a change.
        voice_requested = "voice" in payload
        if not isinstance(voice, str) and isinstance(audio_output, dict) and "voice" in audio_output:
            voice = audio_output["voice"]
            voice_requested = True
        if isinstance(model, str) and self.model is not None and model != self.model:
            raise DuplexConfigError(
                "session.update cannot change model for an open realtime duplex session",
                code="model_update_unsupported",
            )
        if isinstance(model, str) and self.model is None:
            self.model = model
        voice_is_echo = False
        if voice_requested:
            # The echo check is playback-independent: SessionControl re-runs
            # the plugin's runtime_config_for_update on every session.update,
            # and exact-comparing plugins must see the stored spelling even
            # before any audio output.
            requested = _normalized_voice(voice)
            current = _normalized_voice(self.voice)
            voice_is_echo = requested == current
            if audio_started and not voice_is_echo:
                raise DuplexConfigError(
                    "session.update cannot change voice after audio output has started",
                    code="voice_update_after_audio_unsupported",
                )

        # Async-chunk stages are submitted once per epoch, so watermarking is fixed when the session opens
        watermarking = payload.get("watermarking")
        if isinstance(watermarking, bool) and watermarking != self.watermarking:
            raise DuplexConfigError(
                "session.update cannot change watermarking after the session is open",
                code="watermarking_update_unsupported",
            )

        if any(key in payload for key in ("ref_audio", "tts_ref_audio")):
            raise DuplexConfigError(
                "session.update cannot change ref_audio after the session is open", code="ref_audio_update_unsupported"
            )
        if any(key in payload for key in ("ref_audio_path", "tts_ref_audio_path")):
            raise DuplexConfigError(
                "ref_audio_path is not accepted by duplex sessions; use ref_audio URI instead",
                code="unsupported_ref_audio_path",
            )
        extra_body_patch = payload.get("extra_body")
        if isinstance(extra_body_patch, dict):
            if any(key in extra_body_patch for key in ("ref_audio", "tts_ref_audio")):
                raise DuplexConfigError(
                    "session.update cannot change ref_audio after the session is open",
                    code="ref_audio_update_unsupported",
                )
            if any(key in extra_body_patch for key in ("ref_audio_path", "tts_ref_audio_path")):
                raise DuplexConfigError(
                    "ref_audio_path is not accepted by duplex sessions; use ref_audio URI instead",
                    code="unsupported_ref_audio_path",
                )
        if isinstance(payload.get("instructions"), str):
            self.instructions = str(payload["instructions"])
        elif "instructions" in payload and payload.get("instructions") is None:
            self.instructions = None
        if isinstance(voice, str) and not voice_is_echo:
            # An echo keeps the stored spelling: this config is shared across
            # plugins, and some (PersonaPlex) compare the stored voice exactly,
            # so a case or whitespace variant must not overwrite it. A blank
            # value is a clear, the same as an explicit null.
            self.voice = None if _normalized_voice(voice) is None else str(voice)
        elif voice_requested and voice is None:
            # Includes a nested audio.output.voice null, which the guard above
            # already counts as a change request.
            self.voice = None
        response_format = payload.get("output_audio_format") or payload.get("response_format")
        if response_format is None and isinstance(audio_output, dict):
            response_format = audio_output.get("format")
        response_format, rate = parse_realtime_audio_format(response_format)
        if isinstance(response_format, str) and response_format.lower() in REALTIME_OUTPUT_AUDIO_FORMATS:
            previous = self.extra_body.get("realtime_output_audio_format")
            switched, rate = resolve_g711_switch(previous, response_format, rate)
            audio = self.extra_body.get("realtime_audio") if "audio" not in payload else None
            if switched and isinstance(audio, dict) and isinstance(audio.get("output"), dict):
                output = dict(audio["output"])
                output.pop("sample_rate_hz", None)
                output.pop("sample_rate", None)
                if "format" in output:
                    output["format"] = realtime_audio_format_object(response_format, sample_rate_hz=rate)
                elif rate is not None:
                    output["sample_rate_hz"] = rate
                self.extra_body["realtime_audio"] = {**audio, "output": output}
            self.response_format = duplex_response_format(response_format)
            self.extra_body["realtime_output_audio_format"] = response_format.lower()
        if isinstance(payload.get("temperature"), int | float):
            self.temperature = float(payload["temperature"])
        top_p = _session_top_p(payload["top_p"]) if "top_p" in payload else self.top_p
        top_k = _session_top_k(payload["top_k"]) if "top_k" in payload else self.top_k
        self.top_p, self.top_k = top_p, top_k
        if "action_capture" in payload:
            action_capture_patch = _session_action_capture(payload["action_capture"])
            if action_capture_patch != self.action_capture:
                raise DuplexConfigError(
                    "session.update cannot change action_capture after the session is open",
                    code="action_capture_update_unsupported",
                    param="action_capture",
                )
        if "seed" in payload:
            seed_patch = payload["seed"]
            if isinstance(seed_patch, bool) or (seed_patch is not None and not isinstance(seed_patch, int)):
                raise DuplexConfigError("session seed must be an integer or null", code="invalid_seed", param="seed")
            if seed_patch != self.seed:
                raise DuplexConfigError(
                    "session.update cannot change seed after the session is open",
                    code="action_capture_update_unsupported",
                    param="seed",
                )
        speed = payload.get("speed")
        if not isinstance(speed, int | float) and isinstance(audio_output, dict):
            speed = audio_output.get("speed")
        if isinstance(speed, int | float):
            self.speed = float(speed)
        max_tokens = (
            payload.get("max_response_output_tokens")
            if "max_response_output_tokens" in payload
            else payload.get("max_output_tokens")
            if "max_output_tokens" in payload
            else payload.get("max_tokens")
        )
        if "max_response_output_tokens" in payload or "max_output_tokens" in payload or "max_tokens" in payload:
            self.max_tokens = realtime_max_output_tokens(max_tokens)
        if isinstance(payload.get("overlap_policy"), str):
            self.overlap_policy = self._normalize_overlap_policy(str(payload["overlap_policy"]))
        if isinstance(payload.get("overlap_short_ack_ms"), int | float):
            self.overlap_short_ack_ms = max(0, int(payload["overlap_short_ack_ms"]))
        if isinstance(payload.get("overlap_barge_in_ms"), int | float):
            self.overlap_barge_in_ms = max(0, int(payload["overlap_barge_in_ms"]))
        if isinstance(payload.get("overlap_silence_rms"), int | float):
            self.overlap_silence_rms = max(0.0, float(payload["overlap_silence_rms"]))
        if isinstance(payload.get("playback_commit_policy"), str):
            self.playback_commit_policy = self._normalize_playback_commit_policy(str(payload["playback_commit_policy"]))
        if modalities is not None:
            self.modalities = list(modalities)
        # A realtime client resends the whole session. Resolve the deadline the
        # same way ``from_realtime`` does: a top-level key wins over ``extra_body``.
        # Reject only a real change, including set versus unset. Calls may already
        # be pending under the old deadline; a live change would leave "is this
        # result in time?" undecidable.
        extra_body_patch = payload.get("extra_body")
        if TOOL_RESULT_TIMEOUT_KEY in payload:
            timeout_patch: object = payload[TOOL_RESULT_TIMEOUT_KEY]
            timeout_present = True
        elif isinstance(extra_body_patch, dict) and TOOL_RESULT_TIMEOUT_KEY in extra_body_patch:
            timeout_patch = extra_body_patch[TOOL_RESULT_TIMEOUT_KEY]
            timeout_present = True
        else:
            timeout_patch = None
            timeout_present = False
        if timeout_present:
            proposed_timeout = resolve_tool_result_timeout_s({TOOL_RESULT_TIMEOUT_KEY: timeout_patch})
            current_timeout = resolve_tool_result_timeout_s(self.extra_body)
            if proposed_timeout != current_timeout:
                raise DuplexConfigError(
                    "session.update cannot change tool_result_timeout_s after the session is open",
                    code="tool_result_timeout_update_unsupported",
                    param=TOOL_RESULT_TIMEOUT_KEY,
                )
        if isinstance(extra_body_patch, dict):
            resolve_silence_continuation_max_lead_units(extra_body_patch)
            for key in _FUNCTION_CALL_POLICIES:
                if key in extra_body_patch and resolve_function_call_policy(
                    extra_body_patch, key
                ) != resolve_function_call_policy(self.extra_body, key):
                    raise DuplexConfigError(
                        f"session.update cannot change {key} after the session is open",
                        code="function_call_policy_update_unsupported",
                        param=key,
                    )
        if isinstance(payload.get("extra_body"), dict):
            extra = payload["extra_body"]
            self.extra_body.update(
                (k, v) for k, v in extra.items() if k not in ("realtime_audio", "realtime_output_audio_format")
            )
            if isinstance(extra.get("overlap_policy"), str):
                self.overlap_policy = self._normalize_overlap_policy(str(extra["overlap_policy"]))
            if isinstance(extra.get("playback_commit_policy"), str):
                self.playback_commit_policy = self._normalize_playback_commit_policy(
                    str(extra["playback_commit_policy"])
                )
        if TOOL_RESULT_TIMEOUT_KEY in payload:
            # ``extra_body.update`` above would otherwise store the nested value
            # and change a deadline the top-level key just confirmed.
            self.extra_body[TOOL_RESULT_TIMEOUT_KEY] = payload[TOOL_RESULT_TIMEOUT_KEY]
        if isinstance(payload.get("tools"), list):
            self.extra_body["realtime_tools"] = payload["tools"]
        elif "tools" in payload and payload.get("tools") is None:
            self.extra_body.pop("realtime_tools", None)
        if isinstance(payload.get("tool_choice"), str | dict):
            self.extra_body["realtime_tool_choice"] = payload["tool_choice"]
        elif "tool_choice" in payload and payload.get("tool_choice") is None:
            self.extra_body.pop("realtime_tool_choice", None)
        if isinstance(payload.get("metadata"), dict):
            self.extra_body["realtime_metadata"] = dict(payload["metadata"])
        elif "metadata" in payload and payload.get("metadata") is None:
            self.extra_body.pop("realtime_metadata", None)
        if isinstance(payload.get("include"), list):
            self.extra_body["realtime_include"] = list(payload["include"])
        elif "include" in payload and payload.get("include") is None:
            self.extra_body.pop("realtime_include", None)
        if isinstance(payload.get("prompt"), dict):
            self.extra_body["realtime_prompt"] = dict(payload["prompt"])
        elif "prompt" in payload and payload.get("prompt") is None:
            self.extra_body.pop("realtime_prompt", None)
        transcription = input_audio_transcription_config(payload)
        if isinstance(transcription, dict):
            self.extra_body["realtime_input_audio_transcription"] = dict(transcription)
        elif "input_audio_transcription" in payload and payload.get("input_audio_transcription") is None:
            self.extra_body.pop("realtime_input_audio_transcription", None)
        if isinstance(payload.get("input_audio_noise_reduction"), dict):
            self.extra_body["realtime_input_audio_noise_reduction"] = dict(payload["input_audio_noise_reduction"])
        elif "input_audio_noise_reduction" in payload and payload.get("input_audio_noise_reduction") is None:
            self.extra_body.pop("realtime_input_audio_noise_reduction", None)
        if isinstance(audio_input, dict) and isinstance(audio_input.get("noise_reduction"), dict):
            self.extra_body["realtime_input_audio_noise_reduction"] = dict(audio_input["noise_reduction"])
        elif isinstance(audio_input, dict) and audio_input.get("noise_reduction") is None:
            self.extra_body.pop("realtime_input_audio_noise_reduction", None)
        if isinstance(payload.get("audio"), dict):
            self.extra_body["realtime_audio"] = dict(payload["audio"])
        elif "audio" in payload and payload.get("audio") is None:
            self.extra_body.pop("realtime_audio", None)
        if isinstance(payload.get("tracing"), str | dict):
            self.extra_body["realtime_tracing"] = payload["tracing"]
        elif "tracing" in payload and payload.get("tracing") is None:
            self.extra_body.pop("realtime_tracing", None)
        if isinstance(payload.get("turn_detection"), dict):
            self.extra_body["realtime_turn_detection"] = dict(payload["turn_detection"])
        elif "turn_detection" in payload and payload.get("turn_detection") is None:
            self.extra_body["realtime_turn_detection"] = None
        self.extra_body["realtime_session_payload"] = json_safe_realtime_payload(payload)
        return None

    @staticmethod
    def _normalize_overlap_policy(value: str) -> str:
        normalized = value.strip().lower()
        if normalized in {policy.value for policy in DuplexOverlapPolicy}:
            return normalized
        return DuplexOverlapPolicy.LISTEN_ONLY.value

    @staticmethod
    def _normalize_playback_commit_policy(value: str) -> str:
        normalized = value.strip().lower()
        if normalized in {policy.value for policy in DuplexPlaybackCommitPolicy}:
            return normalized
        return DuplexPlaybackCommitPolicy.COMMIT_ALL_ON_DONE.value


@dataclass(frozen=True)
class ResponseCreateOptions:
    instructions: str | None = None
    voice: str | None = None
    response_format: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    speed: float | None = None
    modalities: tuple[str, ...] | None = None
    extra_body: Mapping[str, object] = field(default_factory=dict)

    def apply_to(self, config: DuplexSessionConfig) -> None:
        for field_name in ("instructions", "voice", "response_format", "temperature", "max_tokens", "speed"):
            value = getattr(self, field_name)
            if value is not None:
                setattr(config, field_name, value)
        if self.modalities is not None:
            config.modalities = list(self.modalities)
        config.extra_body.update(self.extra_body)

    @classmethod
    def from_realtime(
        cls,
        response_payload: Mapping[str, object],
        *,
        private_runtime_config_keys: frozenset[str] = frozenset(),
        capabilities: DuplexCapabilities | None = None,
    ) -> ResponseCreateOptions:
        """Parse an OpenAI Realtime ``response`` object into response-scoped options.

        Raises :class:`DuplexConfigError` (``code="unsupported_native_response_options"``)
        for options a model-native duplex session cannot apply per response.
        Private runtime keys in ``extra_body`` are dropped.
        """
        from vllm_omni.engine.duplex.realtime_commands import duplex_response_format
        from vllm_omni.protocol.duplex import (
            REALTIME_OUTPUT_AUDIO_FORMATS,
            parse_realtime_audio_format,
        )

        payload: dict[str, object] = dict(response_payload)
        modalities = _output_modalities(payload)
        audio_config = payload.get("audio")
        audio_output = audio_config.get("output") if isinstance(audio_config, dict) else None
        nested_voice = audio_output.get("voice") if isinstance(audio_output, dict) else None
        unsupported = (
            payload.get("instructions") is not None
            or payload.get("voice") is not None
            or nested_voice is not None
            or payload.get("temperature") is not None
            or payload.get("top_p") is not None
            or payload.get("top_k") is not None
            or any(
                payload.get(field_name) is not None
                for field_name in ("max_response_output_tokens", "max_output_tokens", "max_tokens")
            )
            or payload.get("tools") is not None
            or payload.get("tool_choice") is not None
        )
        instructions = str(payload["instructions"]) if isinstance(payload.get("instructions"), str) else None
        voice = payload.get("voice")
        if not isinstance(voice, str) and isinstance(audio_output, dict):
            voice = audio_output.get("voice")
        voice = str(voice) if isinstance(voice, str) else None
        response_format = payload.get("output_audio_format") or payload.get("response_format")
        if response_format is None and isinstance(audio_output, dict):
            response_format = audio_output.get("format")
        parsed_format, _ = parse_realtime_audio_format(response_format)
        output_audio_format: str | None
        if isinstance(parsed_format, str) and parsed_format.lower() in REALTIME_OUTPUT_AUDIO_FORMATS:
            output_audio_format = str(duplex_response_format(parsed_format))
        else:
            output_audio_format = None
        temperature = (
            float(cast("int | float", payload["temperature"]))
            if isinstance(payload.get("temperature"), int | float)
            else None
        )
        speed = payload.get("speed")
        if not isinstance(speed, int | float) and isinstance(audio_output, dict):
            speed = audio_output.get("speed")
        speed = float(speed) if isinstance(speed, int | float) else None
        if capabilities is not None:
            DuplexSessionConfig(
                modalities=list(modalities) if modalities is not None else None,
                voice=voice,
                speed=speed,
            ).with_output_capabilities(capabilities)
        if unsupported:
            raise DuplexConfigError(
                "response.create options are not supported by a model-native duplex session",
                code="unsupported_native_response_options",
            )
        max_tokens = (
            payload.get("max_response_output_tokens")
            if "max_response_output_tokens" in payload
            else payload.get("max_output_tokens")
            if "max_output_tokens" in payload
            else payload.get("max_tokens")
        )
        if "max_response_output_tokens" in payload or "max_output_tokens" in payload or "max_tokens" in payload:
            token_limit = realtime_max_output_tokens(max_tokens)
        else:
            token_limit = None
        response_extra: dict[str, object] = {}
        conversation = payload.get("conversation")
        if isinstance(conversation, str):
            response_extra["realtime_response_conversation"] = conversation
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            response_extra["realtime_response_metadata"] = dict(metadata)
        prompt = payload.get("prompt")
        if isinstance(prompt, dict):
            response_extra["realtime_response_prompt"] = dict(prompt)
        if isinstance(payload.get("tools"), list):
            response_extra["realtime_response_tools"] = payload["tools"]
        if isinstance(payload.get("tool_choice"), str | dict):
            response_extra["realtime_response_tool_choice"] = payload["tool_choice"]
        extra_body = payload.get("extra_body")
        if isinstance(extra_body, dict):
            response_extra.update(
                (key, value) for key, value in extra_body.items() if key not in private_runtime_config_keys
            )
        return cls(
            instructions=instructions,
            voice=voice,
            response_format=output_audio_format,
            temperature=temperature,
            max_tokens=token_limit,
            speed=speed,
            modalities=modalities,
            extra_body=response_extra,
        )


@dataclass
class DuplexCommittedInput:
    message: dict[str, object]
    turn_id: int
    epoch: int
    input_commit_seq: int


@dataclass
class DuplexAssistantAudioTextMark:
    text_chars: int
    audio_end_ms: int


def realtime_item_to_history_message(item: object) -> dict[str, object] | None:
    """Convert a Realtime conversation item into a chat history message (None when empty)."""
    if not isinstance(item, dict):
        return None
    role = item.get("role")
    if role not in {"system", "user", "assistant"}:
        return None
    content = item.get("content")
    if isinstance(content, str):
        text = content.strip()
        return {"role": role, "content": text} if text else None
    if not isinstance(content, list):
        return None
    text_chunks: list[str] = []
    audio_chunks: list[dict[str, object]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type in {"input_text", "text", "output_text"} and isinstance(part.get("text"), str):
            text_chunks.append(str(part["text"]))
        elif part_type == "input_image" and isinstance(part.get("image_url"), str):
            audio_chunks.append({"type": "image_url", "image_url": {"url": part["image_url"]}})
        elif part_type in {"input_audio", "audio"}:
            audio = part.get("audio") or part.get("data")
            fmt = part.get("format") if isinstance(part.get("format"), str) else "wav"
            if isinstance(audio, str) and audio:
                audio_chunks.append({"type": "audio_url", "audio_url": {"url": f"data:audio/{fmt};base64,{audio}"}})
        elif part_type in {"audio_transcript", "transcript"} and isinstance(part.get("text"), str):
            text_chunks.append(str(part["text"]))
    text = "".join(text_chunks).strip()
    if audio_chunks:
        content_items: list[dict[str, object]] = []
        if text:
            content_items.append({"type": "text", "text": text})
        content_items.extend(audio_chunks)
        return {"role": role, "content": content_items}
    if text:
        return {"role": role, "content": text}
    return None


def realtime_max_output_tokens(value: object) -> int | None:
    """Normalize Realtime max output tokens (``"inf"`` -> ``None``)."""
    from vllm_omni.protocol.duplex import realtime_max_output_tokens as _impl

    return _impl(value)


def input_audio_transcription_config(session_payload: Mapping[str, object]) -> dict[str, object] | None:
    """Return the ``input_audio_transcription`` object of a Realtime session payload."""
    from vllm_omni.protocol.duplex import input_audio_transcription_config as _impl

    return _impl(session_payload)


__all__ = [
    "DuplexAssistantAudioTextMark",
    "DuplexCapabilities",
    "DuplexCommittedInput",
    "DuplexConfigError",
    "DuplexOverlapPolicy",
    "DuplexPlaybackCommitPolicy",
    "DuplexPlaybackCursor",
    "DuplexPlaybackView",
    "DuplexSessionConfig",
    "DuplexSessionState",
    "DuplexTurnEventType",
    "DuplexTurnState",
    "ResponseCreateOptions",
    "input_audio_transcription_config",
    "realtime_item_to_history_message",
    "realtime_max_output_tokens",
]
