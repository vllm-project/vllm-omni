# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Model-neutral value types shared by the duplex engine components.

Immutable DTOs plus the ``DuplexStagePort`` base class that ``DuplexOrchestrator``
implements for the session manager/runner.
"""

from __future__ import annotations

import base64
import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from types import MappingProxyType
from typing import NamedTuple

import regex as re


@dataclass(frozen=True, slots=True)
class DuplexFence:
    """Engine-internal session identity used for stage request ids and stale filtering."""

    session_id: str
    epoch: int = 0
    turn_id: int = 0


class DuplexOutputAction(str, Enum):
    DIRECT_RESPONSE = "direct_response"


@dataclass(frozen=True)
class DuplexInputCapacity:
    """Model-selected context allowance checked on the engine's expanded input."""

    max_context_tokens: int
    reserved_output_tokens: int


@dataclass(frozen=True)
class DuplexAppendPlan:
    prompt: dict[str, object]
    input_capacity: DuplexInputCapacity | None = None
    sampling_params: object | None = None


@dataclass(frozen=True)
class DuplexOutputDecision:
    action: DuplexOutputAction
    metadata: Mapping[str, object] = field(default_factory=dict)
    final_output_type: str = "text"

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class DuplexRequestIdentity:
    session_id: str
    fence: DuplexFence


@dataclass(frozen=True)
class DuplexStageRequestContext:
    request_id: str
    session_id: str
    fence: DuplexFence
    stage_id: int
    final_stage_id: int
    config_generation: int
    sampling_params: tuple[object, ...]
    session_config: Mapping[str, object] = field(default_factory=dict)
    runtime_config: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sampling_params", tuple(self.sampling_params))
        object.__setattr__(self, "session_config", MappingProxyType(dict(self.session_config)))
        object.__setattr__(self, "runtime_config", MappingProxyType(dict(self.runtime_config)))

    @property
    def stage_sampling_params(self) -> object:
        return self.sampling_params[self.stage_id]


@dataclass(frozen=True)
class DuplexStageSubmission:
    context: DuplexStageRequestContext
    prompt: Mapping[str, object]
    already_submitted: bool
    # True: resume/update an existing stage0 id. False: open a new ephemeral id.
    # Distinct from DuplexCapabilities.supports_core_resumable_request.
    resumable: bool = True
    input_capacity: DuplexInputCapacity | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt", MappingProxyType(dict(self.prompt)))


@dataclass(frozen=True)
class DuplexStageSubmissionResult:
    request_id: str
    stage_id: int
    replica_id: int


@dataclass(frozen=True)
class DuplexOutputContext:
    identity: DuplexRequestIdentity
    final_stage_id: int
    segment_finished: bool
    segment_token_ids: tuple[int, ...] = ()
    segment_output_metadata: Mapping[str, object] = field(default_factory=dict)
    # Session stats (RFC #8325): the (epoch, seq) chunks this output finishes
    # handling for. Their spans reach the ledger directly (``on_stage_work``).
    perf_chunks: frozenset[tuple[int, int]] = frozenset()
    # Snapshot the producer's model turn before the bridge advances it. The
    # protocol response can still belong to an earlier, draining Talker turn.
    model_turn_id: int | None = None
    # Set on capture-step deliveries only: the step's serialized payload,
    # validated at ledger ingest, ``None`` when the step sampled no unit.
    segment_capture_payload: bytes | None = None
    # Fail closed: only a producer-marked non-unit step may omit the payload.
    segment_unit_bearing: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "segment_token_ids", tuple(self.segment_token_ids))
        object.__setattr__(
            self,
            "segment_output_metadata",
            MappingProxyType(dict(self.segment_output_metadata)),
        )
        object.__setattr__(self, "perf_chunks", frozenset(self.perf_chunks))


class DuplexStagePort(ABC):
    """Narrow stage-management surface the session runner/manager use (implemented by DuplexOrchestrator)."""

    def check_session_availability(self, session_id: str) -> None:
        """Check for a live replica group without reserving a slot. Legacy ports do nothing."""

    def reserve_session(self, session_id: str) -> None:
        """Atomically reserve capacity, leaving none on error; legacy ports do nothing."""

    async def release_session_window(self, session_id: str) -> None:
        """Release a session's retained model context after its requests have been retired."""

    def release_session(self, session_id: str) -> None:
        """Idempotently release a session's replica reservation after cleanup."""

    def reject_session(self, reason: str) -> None:
        """Observe admission rejection when the stage port enables placement."""

    @property
    @abstractmethod
    def stage_count(self) -> int: ...

    @abstractmethod
    def sampling_defaults(self) -> tuple[object, ...]: ...

    @abstractmethod
    def ensure_request(self, context: DuplexStageRequestContext) -> None: ...

    @abstractmethod
    async def submit(self, submission: DuplexStageSubmission) -> DuplexStageSubmissionResult: ...

    @abstractmethod
    async def cleanup(self, request_ids: list[str], *, abort: bool = False) -> None: ...

    @abstractmethod
    async def abort_requests(self, request_ids: list[str]) -> None: ...

    def turn_controller_stage_id(self) -> int | None:
        """Stage id of the decoupled control-plane sidecar (``duplex_plane_role='turn_controller'``), or None."""
        return None

    async def submit_turn_controller(
        self,
        context: DuplexStageRequestContext,
        prompt: Mapping[str, object],
        *,
        already_submitted: bool,
    ) -> DuplexStageSubmissionResult:
        """Submit one chunk to the persistent control-plane sidecar stage."""
        raise NotImplementedError("This stage port does not host a control-plane turn_controller stage")

    async def close_turn_controller(self, request_id: str, *, abort: bool = True) -> None:
        """Explicitly tear down a control-plane sidecar request (session close or SessionResetPolicy reset)."""
        del request_id, abort


def duplex_data_plane_request_info(result: dict[str, object]) -> tuple[str | None, int | None]:
    stage_results = result.get("stage_results")
    if not isinstance(stage_results, list):
        return None, None
    for item in stage_results:
        if not isinstance(item, dict):
            continue
        inner = item.get("result")
        if not isinstance(inner, dict) or inner.get("data_plane_append") is not True:
            continue
        request_id = inner.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            continue
        response_stage_id = inner.get("response_stage_id")
        return request_id, response_stage_id if isinstance(response_stage_id, int) else None
    return None, None


_RESOURCE_ROLE = re.compile(r"[a-zA-Z0-9_-]+")


def _format_duplex_resource_request_id(session_id: str, epoch: int, role: str) -> str:
    if not role or not _RESOURCE_ROLE.fullmatch(role):
        raise ValueError(f"invalid duplex resource role: {role!r}")
    encoded_session_id = base64.urlsafe_b64encode(session_id.encode("utf-8")).decode("ascii").rstrip("=")
    return f"duplex-s.{encoded_session_id}.e.{epoch}.r.{role}"


_cached_duplex_resource_request_id = lru_cache(maxsize=4096, typed=True)(_format_duplex_resource_request_id)


def duplex_resource_request_id(fence: DuplexFence, role: str) -> str:
    """Cache only built-in values whose equality agrees with their encoded identity."""
    session_id, epoch = fence.session_id, fence.epoch
    if type(session_id) is str and type(epoch) is int and type(role) is str:
        return _cached_duplex_resource_request_id(session_id, epoch, role)
    return _format_duplex_resource_request_id(session_id, epoch, role)


def duplex_ephemeral_stage_request_id(fence: DuplexFence, *, stage_id: int) -> str:
    """Turn-scoped Stage request id for non-resumable (ephemeral) duplex models."""
    return duplex_resource_request_id(fence, f"stage{stage_id}-turn{fence.turn_id}")


def duplex_is_auxiliary_request(request_id: str | None) -> bool:
    fields = _duplex_resource_request_fields(request_id)
    return fields is not None and fields[2].startswith("auxiliary-")


def duplex_turn_controller_request_id(session_id: str) -> str:
    """Epoch-independent persistent request id for a session's control-plane sidecar."""
    return duplex_resource_request_id(DuplexFence(session_id=session_id, epoch=0, turn_id=0), "turn_controller")


def duplex_is_turn_controller_request(request_id: str | None) -> bool:
    """True when ``request_id`` belongs to a decoupled control-plane sidecar stage."""
    fields = _duplex_resource_request_fields(request_id)
    return fields is not None and fields[2] == "turn_controller"


_EPHEMERAL_TURN_IN_REQUEST_ID = re.compile(r"\.r\.stage\d+-turn(\d+)$")


def duplex_turn_id_from_request_id(request_id: str | None) -> int | None:
    """Parse ephemeral ``…r.stage{N}-turn{T}`` ids."""
    if not isinstance(request_id, str):
        return None
    match = _EPHEMERAL_TURN_IN_REQUEST_ID.search(request_id)
    return int(match.group(1)) if match else None


def duplex_same_turn_request_ids(request_id: str, candidate_ids: Iterable[str]) -> list[str]:
    """Other ephemeral stage ids from the same session, epoch, and turn.

    ``request_id`` itself is not included. Non-ephemeral ids are ignored.
    """
    turn_id = duplex_turn_id_from_request_id(request_id)
    if turn_id is None or ".r." not in request_id:
        return []
    prefix = request_id.rsplit(".r.", 1)[0] + ".r."
    return [
        candidate
        for candidate in candidate_ids
        if candidate != request_id
        and isinstance(candidate, str)
        and candidate.startswith(prefix)
        and duplex_turn_id_from_request_id(candidate) == turn_id
    ]


def _duplex_resource_request_fields(request_id: str | None) -> tuple[str, str, str] | None:
    """Split ``duplex-s.<b64url>.e.<epoch>.r.<role>`` or return None."""
    if not isinstance(request_id, str):
        return None
    parts = request_id.split(".")
    if len(parts) != 6 or parts[0] != "duplex-s" or parts[2] != "e" or parts[4] != "r":
        return None
    return parts[1], parts[3], parts[5]


def duplex_session_id_from_request_id(request_id: str | None) -> str | None:
    """Decode the session id from ``duplex-s.<b64url>.e.<epoch>.r.<role>``."""
    fields = _duplex_resource_request_fields(request_id)
    if fields is None:
        return None
    encoded, _, _ = fields
    return _decode_session_id(encoded)


def _decode_session_id(encoded: str) -> str | None:
    pad = "=" * (-len(encoded) % 4)
    try:
        return base64.urlsafe_b64decode(encoded + pad).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None


class DuplexResourceRequestFields(NamedTuple):
    session_id: str
    epoch: int
    role: str


def parse_duplex_resource_request_id(request_id: str | None) -> DuplexResourceRequestFields | None:
    """Return the logical session, numeric epoch and role of a duplex resource."""
    fields = _duplex_resource_request_fields(request_id)
    if fields is None:
        return None
    encoded, epoch, role = fields
    if not role or not _RESOURCE_ROLE.fullmatch(role):
        return None
    try:
        number = int(epoch)
    except ValueError:
        return None
    session_id = _decode_session_id(encoded)
    if session_id is None or base64.urlsafe_b64encode(session_id.encode()).decode("ascii").rstrip("=") != encoded:
        return None
    return DuplexResourceRequestFields(session_id, number, role)


def duplex_resource_request_belongs_to_session(request_id: str, session_id: str) -> bool:
    """Return whether a current-format resource request belongs to a session."""
    parsed = parse_duplex_resource_request_id(request_id)
    return parsed is not None and parsed.session_id == session_id


__all__ = [
    "ToolCallAbandonReason",
    "abandoned_tool_call_notice",
    "DuplexFence",
    "DuplexAppendPlan",
    "DuplexOutputAction",
    "DuplexOutputContext",
    "DuplexOutputDecision",
    "DuplexRequestIdentity",
    "DuplexStagePort",
    "DuplexStageRequestContext",
    "DuplexStageSubmission",
    "DuplexStageSubmissionResult",
    "DuplexToolCall",
    "DuplexToolExchange",
    "duplex_data_plane_request_info",
    "duplex_ephemeral_stage_request_id",
    "duplex_turn_id_from_request_id",
    "DuplexResourceRequestFields",
    "parse_duplex_resource_request_id",
    "duplex_resource_request_belongs_to_session",
    "duplex_resource_request_id",
    "duplex_same_turn_request_ids",
    "duplex_session_id_from_request_id",
]


@dataclass(frozen=True, slots=True)
class DuplexToolCall:
    """A function invocation as issued, including its original JSON arguments."""

    call_id: str
    name: str
    arguments: str
    response_id: str | None = None


@dataclass(frozen=True, slots=True)
class DuplexToolExchange:
    """One call and its result, carried through response preparation and commit."""

    call: DuplexToolCall
    output: str
    source_id: int | None = None


class ToolCallAbandonReason(str, Enum):
    """Why a call ended without a usable result, or was refused as a repeat."""

    TIMEOUT = "timeout"
    EPOCH_CANCELLED = "epoch_cancelled"
    CLIENT_CANCELLED = "client_cancelled"
    CLIENT_FAILED = "client_failed"
    #: Not a settlement: a repeat of an abandoned call, never exposed or recorded.
    SUPPRESSED = "suppressed"


def abandoned_tool_call_notice(reason: ToolCallAbandonReason) -> str:
    """The fixed status a plugin shows the model. It never carries client text."""
    return json.dumps(
        {
            "status": "abandoned",
            "reason": reason.value,
            "instruction": "This tool call did not complete. Do not call it again unless the user asks.",
        },
        separators=(",", ":"),
    )
