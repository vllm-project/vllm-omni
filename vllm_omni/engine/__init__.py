# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Engine components for vLLM-Omni.
"""

import hashlib
from array import array
from collections.abc import Sequence
from typing import Any, TypeAlias

import msgspec
import torch
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
)

# Stable stop-reason prefix shared by the scheduler and duplex client errors.
CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"


# Where a receiver gets a request's stage payload: the sender's connector address, or the
# serialized payload itself for a run request.
PayloadSenderInfo: TypeAlias = dict[str, Any] | bytes


def token_prefix_digest(token_ids: Sequence[int]) -> bytes:
    """Content digest that lets EngineCore verify a resident prefix it is not sent."""
    return hashlib.blake2b(array("q", token_ids).tobytes(), digest_size=16).digest()


class PromptEmbedsPayload(msgspec.Struct):
    """Serialized prompt embeddings payload for direct transfer.

    data: raw bytes of the tensor in row-major order
    shape: [seq_len, hidden_size]
    dtype: torch dtype name (e.g., "float16", "float32")
    """

    data: bytes
    shape: list[int]
    dtype: str


class AdditionalInformationEntry(msgspec.Struct):
    """One entry of additional_information.

    Three supported forms are encoded:
      - tensor: data/shape/dtype
      - list: a Python list (msgspec-serializable)
      - scalar: a Python scalar (msgspec-serializable)
    Exactly one of (tensor_data, list_data, scalar_data) should be non-None.
    """

    # Tensor form
    tensor_data: bytes | None = None
    tensor_shape: list[int] | None = None
    tensor_dtype: str | None = None

    # List form
    list_data: list[Any] | None = None

    # Scalar form
    scalar_data: Any | None = None


class AdditionalInformationPayload(msgspec.Struct):
    """Serialized dictionary payload for additional_information.

    Keys are strings; values are encoded as AdditionalInformationEntry.
    """

    entries: dict[str, AdditionalInformationEntry]


class OmniEngineCoreRequest(EngineCoreRequest):
    """Engine core request for omni models with embeddings support.

    Extends the base EngineCoreRequest with support for additional
    information payloads, enabling direct transfer of pre-computed data
    between pipeline stages.

    Note: prompt_embeds is inherited from EngineCoreRequest
    (torch.Tensor | None). PromptEmbedsPayload should be decoded to
    torch.Tensor before constructing this request.

    Attributes:
        additional_information: Optional serialized additional information
            dictionary containing tensors or lists to pass along with the request
        return_hidden_states: Per-request opt-in for returning the policy
            stage's last-layer hidden states (the tensor its logits head
            consumes) through ``CompletionOutput.multimodal_output`` under
            the ``"teacher_hidden_states"`` key. RL teacher rollouts
            (on-policy distillation) use this signal; ordinary requests
            leave it off so no device-to-host copy is paid.
    """

    # Optional additional information dictionary (serialized)
    additional_information: AdditionalInformationPayload | None = None
    # Runner-owned runtime payload. This is materialized directly into
    # GPUModelRunner.model_intermediate_buffer instead of using the deprecated
    # additional_information request transport.
    model_intermediate_buffer: dict[str, Any] | None = None
    payload_sender_info: PayloadSenderInfo | None = None
    # Typed per-request opt-in; lifted from SamplingParams.extra_args by the
    # ingress builder so the wire contract stays explicit.
    return_hidden_states: bool = False
    resume_from_full_prompt: bool = False
    # For turn deltas, frontend token IDs include the resident prefix for
    # output processing/prewarm; transport sends only the suffix below.
    # mm_features describe only that suffix and keep suffix-relative offsets.
    append_prefix_length: int | None = None
    append_prefix_digest: bytes | None = None

    def for_engine_submission(self) -> "OmniEngineCoreRequest":
        if self.append_prefix_length is None:
            return self
        if self.prompt_token_ids is None or not 0 <= self.append_prefix_length < len(self.prompt_token_ids):
            raise ValueError("Turn append requires a valid resident prefix and non-empty token suffix")
        request = self.from_request(self)
        request.prompt_token_ids = self.prompt_token_ids[self.append_prefix_length :]
        request.append_prefix_digest = token_prefix_digest(self.prompt_token_ids[: self.append_prefix_length])
        return request

    @classmethod
    def from_request(
        cls,
        request: EngineCoreRequest,
        *,
        prompt_embeds: torch.Tensor | None = None,
        additional_information: AdditionalInformationPayload | None = None,
        model_intermediate_buffer: dict[str, Any] | None = None,
        payload_sender_info: PayloadSenderInfo | None = None,
        return_hidden_states: bool | None = None,
    ) -> "OmniEngineCoreRequest":
        """Clone an EngineCoreRequest into an OmniEngineCoreRequest with optional payload overrides."""

        if prompt_embeds is None:
            prompt_embeds = request.prompt_embeds
        if additional_information is None:
            additional_information = getattr(request, "additional_information", None)
        if model_intermediate_buffer is None:
            model_intermediate_buffer = getattr(request, "model_intermediate_buffer", None)
        if payload_sender_info is None:
            payload_sender_info = getattr(request, "payload_sender_info", None)
        if return_hidden_states is None:
            return_hidden_states = getattr(request, "return_hidden_states", False)

        return cls(
            request_id=request.request_id,
            prompt_token_ids=request.prompt_token_ids,
            prompt_is_token_ids=request.prompt_is_token_ids,
            mm_features=request.mm_features,
            sampling_params=request.sampling_params,
            pooling_params=request.pooling_params,
            arrival_time=request.arrival_time,
            lora_request=request.lora_request,
            cache_salt=request.cache_salt,
            data_parallel_rank=request.data_parallel_rank,
            prompt_embeds=prompt_embeds,
            client_index=request.client_index,
            current_wave=request.current_wave,
            priority=request.priority,
            trace_headers=request.trace_headers,
            resumable=request.resumable,
            resume_from_full_prompt=getattr(request, "resume_from_full_prompt", False),
            append_prefix_length=getattr(request, "append_prefix_length", None),
            append_prefix_digest=getattr(request, "append_prefix_digest", None),
            external_req_id=request.external_req_id,
            session_id=request.session_id,
            kv_hints=request.kv_hints,
            reasoning_ended=request.reasoning_ended,
            reasoning_parser_kwargs=request.reasoning_parser_kwargs,
            abort_immediately=request.abort_immediately,
            additional_information=additional_information,
            model_intermediate_buffer=model_intermediate_buffer,
            payload_sender_info=payload_sender_info,
            return_hidden_states=return_hidden_states,
        )


class OmniEngineCoreOutput(EngineCoreOutput):
    # Dedicated channel for multimodal outputs (image/audio/latent).
    # pooling_output is inherited from EngineCoreOutput as torch.Tensor | None
    # and retains its original vLLM semantics for pooling/embedding tasks.
    multimodal_output: dict[str, torch.Tensor] | None = None
    # Bytes-serialized carrier for a dict-shaped pooling_output (MR V2 cross-stage
    # hidden/codec handoff). vLLM strictly decodes ``pooling_output`` as a
    # ``torch.Tensor``, so a per-request dict payload cannot ride that field. The
    # producer (OmniARScheduler) sets ``pooling_output=None`` and serializes the
    # dict here; the consumer (StagePool.read_llm_raw_output) rehydrates it back into
    # ``pooling_output`` after decode. Tensor pooling outputs are unaffected.
    pooling_output_payload: AdditionalInformationPayload | None = None
    # Finished flag for streaming input segment
    is_segment_finished: bool | None = False
    # Streaming update prompt length
    new_prompt_len_snapshot: int | None = None
    # Authoritative segment count when the native plane suppresses token IPC.
    num_generation_tokens: int | None = None
    # Coalesced decode steps have no recoverable per-step ITL samples.
    is_coalesced: bool = False
    # A request's serialized stage payload; this is only used for run requests
    stage_payload: bytes | None = None
    # Serialized per-step capture payload; ``stage_payload`` is owned by the
    # run-request return path, so capture gets its own carrier.
    action_capture_payload: bytes | None = None
    # True when this delivery's step sampled a unit. False means the producer
    # sampled nothing, so a missing payload is not a transit loss.
    action_capture_expected: bool = False
    # Duplex session stats (RFC #8325): [epoch, seq, start_ns, duration_ns] step
    # spans of measured duplex chunks, the producing step's chunk last.
    stage_work: list[list[int]] | None = None
    # Talker/async-chunk segment identity for this poll. Duplex stamp copies it
    # onto processed outputs so sentence-TTS park can tell leftover 2150 from
    # the next utterance. Not the chunk-transfer adapter watermark.
    segment_generation: int | None = None


class OmniEngineCoreOutputs(EngineCoreOutputs):
    outputs: list[OmniEngineCoreOutput] = []
