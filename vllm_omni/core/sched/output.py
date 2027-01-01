# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass, field, fields
from typing import Any

from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.request import Request

from vllm_omni.core.sched.hybrid_checkpoint import HybridCheckpointOp
from vllm_omni.core.sched.window_policy import WindowOperation
from vllm_omni.engine import AdditionalInformationPayload, PayloadSenderInfo

_NEW_REQUEST_DATA_FIELD_NAMES = tuple(f.name for f in fields(NewRequestData))
_NEW_REQUEST_DATA_FIELD_SET = frozenset(_NEW_REQUEST_DATA_FIELD_NAMES)
_OMNI_NEW_REQUEST_DATA_EXTRA_FIELDS = frozenset(
    {
        "external_req_id",
        "additional_information",
        "model_intermediate_buffer",
        "resumable",
        "return_hidden_states",
        "segment_generation",
        "client_index",
    }
)


@dataclass
class OmniNewRequestData(NewRequestData):
    """New request data for omni models with embeddings support.

    Extends NewRequestData to include additional information for direct
    transfer between pipeline stages.

    Note: prompt_embeds is inherited from NewRequestData
    (torch.Tensor | None).

    Args:
        external_req_id: Optional external request ID for tracking
        additional_information: Optional serialized or materialized additional information
            dictionary containing tensors or lists
        model_intermediate_buffer: Optional runner-owned payload for
            GPUModelRunner.model_intermediate_buffer
    """

    external_req_id: str | None = None
    additional_information: AdditionalInformationPayload | dict[str, object] | None = None
    model_intermediate_buffer: dict[str, object] | None = None
    resumable: bool = False
    # Typed per-request opt-in for last-layer hidden-state return
    # (RL teacher rollouts); read by the MRv2 runner's add_requests.
    return_hidden_states: bool = False
    segment_generation: int | None = None
    client_index: int = 0

    @classmethod
    def from_base(
        cls,
        data: NewRequestData,
        request: Request | None,
    ) -> "OmniNewRequestData":
        """Preserve upstream request data while attaching Omni payloads."""
        if (
            cls is OmniNewRequestData
            and type(data) is NewRequestData
            and cls.__dataclass_fields__.keys() == _NEW_REQUEST_DATA_FIELD_SET | _OMNI_NEW_REQUEST_DATA_EXTRA_FIELDS
        ):
            src_dict = getattr(data, "__dict__", None)
            if isinstance(src_dict, dict) and (
                _NEW_REQUEST_DATA_FIELD_SET <= src_dict.keys()
                if type(src_dict) is dict
                else all(name in src_dict for name in _NEW_REQUEST_DATA_FIELD_NAMES)
            ):
                obj = object.__new__(cls)
                dst = obj.__dict__
                if type(src_dict) is dict and len(src_dict) == len(_NEW_REQUEST_DATA_FIELD_NAMES):
                    dst.update(src_dict)
                else:
                    for name in _NEW_REQUEST_DATA_FIELD_NAMES:
                        dst[name] = src_dict[name]
                dst["external_req_id"] = getattr(request, "external_req_id", None)
                dst["additional_information"] = getattr(request, "additional_information", None)
                dst["model_intermediate_buffer"] = getattr(request, "model_intermediate_buffer", None)
                dst["resumable"] = bool(getattr(request, "resumable", False))
                dst["return_hidden_states"] = bool(getattr(request, "return_hidden_states", False))
                dst["segment_generation"] = getattr(request, "_omni_segment_generation", None)
                dst["client_index"] = int(getattr(request, "client_index", 0) or 0)
                return obj
        base_data = {name: getattr(data, name) for name in _NEW_REQUEST_DATA_FIELD_NAMES}
        return cls(
            **base_data,
            external_req_id=getattr(request, "external_req_id", None),
            additional_information=getattr(request, "additional_information", None),
            model_intermediate_buffer=getattr(request, "model_intermediate_buffer", None),
            resumable=bool(getattr(request, "resumable", False)),
            return_hidden_states=bool(getattr(request, "return_hidden_states", False)),
            segment_generation=getattr(request, "_omni_segment_generation", None),
            client_index=int(getattr(request, "client_index", 0) or 0),
        )

    @classmethod
    def from_request(
        cls,
        request: Request,
        block_ids: tuple[list[int], ...],
        prefill_token_ids: list[int] | None = None,
    ) -> "OmniNewRequestData":
        """Create OmniNewRequestData from a Request object.

        Args:
            request: Request object to convert
            block_ids: Tuple of block ID lists for KV cache allocation
            prefill_token_ids: Optional prefill token IDs for v2 model runner

        Returns:
            OmniNewRequestData instance with data from the request
        """
        return cls(
            req_id=request.request_id,
            external_req_id=getattr(request, "external_req_id", None),
            prompt_token_ids=request.prompt_token_ids,
            mm_features=request.mm_features,
            sampling_params=request.sampling_params,
            pooling_params=request.pooling_params,
            block_ids=block_ids,
            num_computed_tokens=request.num_computed_tokens,
            lora_request=request.lora_request,
            prompt_embeds=getattr(request, "prompt_embeds", None),
            prompt_is_token_ids=getattr(request, "prompt_is_token_ids", None),
            prefill_token_ids=prefill_token_ids,
            additional_information=getattr(request, "additional_information", None),
            model_intermediate_buffer=getattr(request, "model_intermediate_buffer", None),
            resumable=bool(getattr(request, "resumable", False)),
            return_hidden_states=bool(getattr(request, "return_hidden_states", False)),
            segment_generation=getattr(request, "_omni_segment_generation", None),
            client_index=int(getattr(request, "client_index", 0) or 0),
        )


@dataclass
class OmniCachedRequestData(CachedRequestData):
    """Cached request data for omni models with embeddings support.

    Args:
        prompt_token_ids: Mapping from request ID to list of prompt token IDs
    """

    prompt_token_ids: dict[str, list[int]] = field(default_factory=dict)
    additional_information: dict[str, dict | None] = field(default_factory=dict)


@dataclass
class OmniChunkRecvHandle:
    """Minimal identifier carried from scheduler to runner for input-receive
    registration.

    The runner's ``register_chunk_recv`` only consumes ``request_id`` and
    ``external_req_id`` from each pending request, so we ship just those
    two fields instead of the full Request object.  Concrete typing
    keeps msgspec serialization deterministic across IPC (default,
    PD-disagg, multi-node executor variants) and avoids the
    ``list[Any]`` fallback path.
    """

    request_id: str
    external_req_id: str | None = None
    payload_sender_info: PayloadSenderInfo | None = None
    client_index: int = 0


@dataclass
class OmniRequestPrewarm:
    """Warm-up payload for an async-chunk placeholder, handed to the runner once.

    The orchestrator attaches it to a downstream stage's prewarm placeholder so
    the model can prepare per-request state before the first chunk arrives.
    ``payload`` is the ``ASYNC_CHUNK_PREWARM_NS`` namespace of the placeholder's
    additional_information, deserialized (e.g. ``{"ref_audio": Tensor,
    "ref_audio_sr": int}``).
    """

    request_id: str
    payload: dict[str, Any]


@dataclass
class OmniChunkCommit:
    """Scheduler decision for one worker-owned resumable output."""

    request_id: str
    token_ids: list[int]
    segment_finished: bool = False
    request_finished: bool = False
    discard: bool = False


@dataclass
class OmniSchedulerOutput(SchedulerOutput):
    """Scheduler output with omni-specific transfer metadata.

    ``parked_duplex_req_ids`` identifies temporary Stage 0 row releases in
    ``preempted_req_ids``, including sessions with an append already queued.
    """

    finished_requests_needing_kv_transfer: dict[str, dict] = field(default_factory=dict)
    pending_input_registrations: list[OmniChunkRecvHandle] = field(default_factory=list)
    data_plane_terminal_req_ids: set[str] = field(default_factory=set)
    input_terminal_req_ids: set[str] = field(default_factory=set)
    input_segment_finished_req_ids: set[str] = field(default_factory=set)
    pending_request_prewarms: list[OmniRequestPrewarm] = field(default_factory=list)
    chunk_commits: list[OmniChunkCommit] = field(default_factory=list)
    resume_chunk_receivers: set[str] = field(default_factory=set)
    # Aborted, errored, and ignored requests whose pending full payloads
    # must be dropped instead of flushed. Empty unless the scheduler recorded
    # one of those terminal statuses.
    discarded_req_ids: set[str] = field(default_factory=set)
    #: Apply in list order before worker cleanup, including steps with no scheduled tokens.
    duplex_carry_ops: list[WindowOperation] = field(default_factory=list)
    #: Atomic hybrid (KV + GDN/Mamba) checkpoint save/restore/release ops.
    omni_checkpoint_ops: list[HybridCheckpointOp] = field(default_factory=list)
    #: Next-queued duplex append envelopes peeked (not popped) for CPU-only
    #: lookahead during the current step's GPU execution shadow (TP1/PP1 only).
    duplex_lookahead_buffers: list[dict[str, object]] | None = None
    parked_duplex_req_ids: set[str] = field(default_factory=set)
