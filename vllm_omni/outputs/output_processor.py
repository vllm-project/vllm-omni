# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Iterable
from dataclasses import fields as dataclass_fields
from itertools import count
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.outputs import CompletionOutput, PoolingOutput, PoolingRequestOutput, RequestError, RequestOutput
from vllm.sampling_params import RequestOutputKind
from vllm.tokenizers import TokenizerLike
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor as VLLMOutputProcessor
from vllm.v1.engine.output_processor import (
    OutputProcessorOutput,
    RequestOutputCollector,
    RequestState,
)
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.metrics.stats import IterationStats, RequestStateStats
from vllm.v1.outputs import LogprobsLists

if TYPE_CHECKING:
    from vllm.v1.engine.admission_control import SharedAdmissionStats

from vllm_omni.data_entry_keys import flatten_payload, unflatten_payload
from vllm_omni.metrics import definitions as defs
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.mm_outputs import MultimodalCompletionOutput, MultimodalPayload
from vllm_omni.outputs.multimodal_accumulation import (
    drain_delta_payload,
    is_non_final_delta_audio_chunk,
    replace_nemotron_snapshot_keys,
    replace_snapshot_keys,
)
from vllm_omni.outputs.output_modality import OutputModality

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _modality_to_type_string(modality: OutputModality) -> str:
    """Convert an OutputModality flag to a lowercase type string."""
    try:
        if OutputModality.AUDIO in modality:
            return "audio"
        if OutputModality.IMAGE in modality:
            return "image"
        if OutputModality.LATENT in modality:
            return "latent"
        if OutputModality.TOKEN_IDS in modality:
            return "token_ids"
    except TypeError:
        # Flag identity mismatch (e.g. after module reload in tests).
        name = getattr(modality, "name", "") or ""
        lowered = name.lower()
        if "audio" in lowered:
            return "audio"
        if "image" in lowered:
            return "image"
        if "latent" in lowered:
            return "latent"
        if "token_ids" in lowered:
            return "token_ids"
    return "text"


def _logprobs_rows(carrier: object) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return a logprobs carrier's ``(token_ids, logprobs, ranks)`` rows as numpy.

    Accepts both shapes that reach the omni output processor: upstream's
    ``LogprobsLists`` (already numpy) and ``LogprobsTensors`` (torch), which is
    what omni's schedulers attach per output. Returns ``None`` when the carrier
    is missing or does not expose the three leading arrays.
    """
    if carrier is None or not isinstance(carrier, tuple | list):
        return None
    if len(carrier) < 3:
        return None
    token_ids, logprobs, ranks = carrier[0], carrier[1], carrier[2]

    def _as_numpy(value: object) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    return _as_numpy(token_ids), _as_numpy(logprobs), _as_numpy(ranks)


# Upstream pads sampled-token arrays with PLACEHOLDER_TOKEN_ID (-1, see
# ``SamplerOutput.sampled_token_ids``) and gives a candidate that does not
# exist a -inf logprob. The constants are mirrored here rather than imported
# because their home module pulls in the sampler's device dependencies.
_LOGPROB_PAD_TOKEN_ID = -1
_LOGPROB_PAD_VALUE = float("-inf")


def _pad_logprob_columns(array: np.ndarray, width: int, fill: int | float) -> np.ndarray:
    """Right-pad a ``[num_rows, k]`` logprobs array out to ``width`` columns."""
    missing = width - int(array.shape[1])
    if missing <= 0:
        return array
    return np.pad(array, ((0, 0), (0, missing)), mode="constant", constant_values=fill)


def _resolve_collect_stats(
    collect_stats: bool | None,
    log_stats: bool | None,
    *,
    owner: str,
    default: bool | None = None,
) -> bool:
    """Resolve upstream's ``collect_stats`` against Omni's legacy ``log_stats``.

    vLLM 0.35 renamed the stats flag from ``log_stats`` to ``collect_stats`` on
    both ``OutputProcessor`` and the EngineCore clients. Omni's own callers
    (stage runtime, tests) still pass ``log_stats``, so it stays accepted as a
    keyword alias everywhere.

    Precedence is the same in every Omni constructor: an explicit
    ``collect_stats`` (upstream's name) wins, ``log_stats`` is used when only it
    was given, and two explicit values that disagree are a caller bug and raise
    instead of silently dropping one. ``default`` is the value for "neither was
    given"; ``None`` makes the flag required, matching upstream
    ``OutputProcessor``, which takes it as a required keyword.

    NOTE: ``vllm_omni.engine.stage_engine_core_client`` keeps a byte-identical
    copy of this helper so the client package is not imported from the outputs
    package (and vice versa). ``tests/engine/test_rc_stats_packed.py`` locks the
    two copies to the same truth table; change both together.
    """
    if collect_stats is not None and log_stats is not None and bool(collect_stats) != bool(log_stats):
        raise ValueError(
            f"{owner} got conflicting stats flags: collect_stats={collect_stats!r} "
            f"and log_stats={log_stats!r} are two names for one flag."
        )
    if collect_stats is not None:
        return bool(collect_stats)
    if log_stats is not None:
        return bool(log_stats)
    if default is None:
        raise TypeError(f"{owner} requires collect_stats (upstream name) or log_stats (omni alias)")
    return default


_TPOT_ELAPSED_MS = "_tpot_elapsed_ms"
_TPOT_INTERVALS = "_tpot_intervals"


def _mean_time_per_output_token_ms(stats: RequestStateStats) -> float:
    output_intervals = stats.num_generation_tokens - 1
    if output_intervals <= 0:
        return 0.0
    decode_time_s = max(stats.last_token_ts - stats.first_token_ts, 0.0)
    return decode_time_s * 1000.0 / float(output_intervals)


def _accumulate_segment_tpot(record: dict[str, object], *, elapsed_ms: float, new_tokens: int) -> None:
    """Weight one decode step by its token count. ITL stays one sample per step."""
    if new_tokens <= 0:
        return
    total_elapsed_ms = float(cast(float, record.get(_TPOT_ELAPSED_MS) or 0.0)) + elapsed_ms
    total_intervals = int(cast(int, record.get(_TPOT_INTERVALS) or 0)) + new_tokens
    record[_TPOT_ELAPSED_MS] = total_elapsed_ms
    record[_TPOT_INTERVALS] = total_intervals
    record["vllm_tpot_ms"] = total_elapsed_ms / float(total_intervals)


def _native_phase_metrics(stats: RequestStateStats) -> dict[str, float | int]:
    """Return the observed queue/prefill/decode split of a finished request.

    The intervals match vLLM's ``FinishedRequestStats`` (queued_time,
    prefill_time, decode_time). vLLM leaves a timestamp at 0.0 when its
    engine-core event never arrived; subtracting it would invent a duration,
    so such intervals, and any that would be negative, are omitted instead
    of reported as 0.
    """
    metrics: dict[str, float | int] = {}
    queued_ts, scheduled_ts = stats.queued_ts, stats.scheduled_ts
    first_ts, last_ts = stats.first_token_ts, stats.last_token_ts
    if queued_ts > 0 and scheduled_ts >= queued_ts:
        metrics[defs.VLLM_QUEUED_MS] = (scheduled_ts - queued_ts) * 1000.0
    if scheduled_ts > 0 and first_ts >= scheduled_ts:
        metrics[defs.VLLM_PREFILL_MS] = (first_ts - scheduled_ts) * 1000.0
    if first_ts > 0 and last_ts >= first_ts:
        metrics[defs.VLLM_DECODE_MS] = (last_ts - first_ts) * 1000.0
    if queued_ts > 0 or scheduled_ts > 0:
        # PREEMPTED rides the same engine-core event stream as QUEUED and
        # SCHEDULED, so a zero count only means something once that stream
        # was observed.
        metrics[defs.VLLM_NUM_PREEMPTIONS] = int(stats.num_preemptions)
    return metrics


def _warn_on_dropped_pooling_keys(pooling_output: Any, mm_output: Any) -> None:
    """Flag pooling-only keys, which the authoritative multimodal field drops.

    Every in-tree producer mirrors one payload on both channels or sets only
    one, so a difference means a producer broke that contract and the next
    stage loses data. Only missing keys are flagged: a key on both channels
    with different values still resolves to ``multimodal_output`` silently,
    so this is not a full mirror-consistency check. The warning repeats once
    per distinct set of dropped keys.
    """
    if not isinstance(pooling_output, dict) or not isinstance(mm_output, dict):
        return
    dropped = flatten_payload(pooling_output).keys() - flatten_payload(mm_output).keys()
    if dropped:
        logger.warning_once(
            "Dropping pooling_output keys not carried by multimodal_output: %s",
            ", ".join(sorted(dropped)),
        )


class OmniRequestState(RequestState):
    """Request state for omni models, tracking multimodal outputs.

    Extends the base RequestState with support for accumulating
    multimodal tensor outputs (e.g., images, audio, latents) that
    are produced incrementally during generation.
    """

    # The orchestrator owns one output processor per logical stage, shared by its replicas.
    _duplex_audio_buffers = count(1)
    sent_tokens_offset: int

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        # arrival_time is always passed as a keyword argument by the sole caller
        # (from_new_request).  The *args fallback via positional index was removed
        # because upstream RequestState.__init__ reorders parameters between
        # releases, making args[12] fragile.
        arrival_time = kwargs.get("arrival_time")
        # vLLM 0.34 types EngineCoreRequest.prompt_token_ids as a 32-bit int
        # ndarray at runtime (msgspec array_like), and the in-process
        # orchestrator forwards that array here, but the client-side
        # RequestState contract is a plain list (truthiness checks and
        # list.extend in the base apply_streaming_update).  Normalize once so
        # every consumer of this state sees list[int].
        prompt_token_ids = kwargs.get("prompt_token_ids")
        if isinstance(prompt_token_ids, np.ndarray):
            kwargs["prompt_token_ids"] = prompt_token_ids.tolist()
        super().__init__(*args, **kwargs)
        self.is_pooling_request = False
        self.native_text_stats = RequestStateStats(arrival_time=float(arrival_time or 0.0))
        # Omni-specific: multimodal output accumulation
        # TODO: mm_type is per-request, not per-key. If a model ever produces
        # both audio and latent outputs, the modality type would flip on each
        # add_multimodal_tensor() call. Consider tracking per-key modality
        # types (e.g. dict[str, str]) for future multi-output models.
        self.mm_type: str | None = None
        self.mm_accumulated: MultimodalPayload = MultimodalPayload()
        self._duplex_audio_generation = next(self._duplex_audio_buffers)
        self._duplex_audio_drain = 0

    def apply_streaming_update(self, update) -> None:
        # Streaming updates are built from EngineCoreRequest.prompt_token_ids
        # (a 32-bit ndarray on this side, see __init__); the base
        # implementation evaluates ``update.prompt_token_ids or ()`` and
        # extends self.prompt_token_ids with it, so hand it a plain list.
        if isinstance(update.prompt_token_ids, np.ndarray):
            update.prompt_token_ids = update.prompt_token_ids.tolist()
        super().apply_streaming_update(update)
        self.native_text_stats = RequestStateStats(arrival_time=float(update.arrival_time or 0.0))

    def add_multimodal_tensor(self, payload: Any | None, mm_type: str | None) -> None:
        """Accumulate a multimodal tensor payload into the request state.

        Normalizes incoming payloads (dict or raw tensor) into a
        MultimodalPayload and merges with any previously accumulated data.
        Uses list-based deferred concatenation to avoid O(n²) repeated
        torch.cat calls.
        """
        if payload is None:
            return
        try:
            if mm_type:
                self.mm_type = mm_type.lower()
            modality_key = self.mm_type or "hidden"

            incoming = MultimodalPayload.from_raw(payload, modality_key)
            if incoming is not None:
                replace_snapshot_keys(self.mm_accumulated, incoming)
                replace_nemotron_snapshot_keys(self.mm_accumulated, incoming)
                self.mm_accumulated = self.mm_accumulated.merged_with(incoming)
        except (ValueError, TypeError, RuntimeError):
            logger.exception("Error accumulating multimodal tensor")

    def _consolidate_multimodal_tensors(self) -> None:
        """Consolidate accumulated tensor lists into single tensors.

        Uses TensorAccumulationStrategy derived from the output modality
        (with any per-key override applied) to determine concatenation
        behavior. Metadata values always use REPLACE (keep latest).
        """
        if self.mm_accumulated.is_empty:
            return

        try:
            modality = OutputModality.from_string(self.mm_type)
        except (ValueError, KeyError):
            modality = OutputModality.TEXT

        try:
            self.mm_accumulated.consolidate_tensors(modality)
            self.mm_accumulated.consolidate_metadata()
        except (RuntimeError, TypeError, KeyError):
            logger.exception("Error consolidating multimodal tensors")

    # Preserve native pooling outputs and attach multimodal generation data
    # to completion outputs.
    def make_request_output(
        self,
        new_token_ids: list[int],
        pooling_output: torch.Tensor | None,
        finish_reason: FinishReason | None,
        stop_reason: int | str | None,
        kv_transfer_params: dict[str, Any] | None = None,
        ec_transfer_params: dict[str, Any] | None = None,
        error: RequestError | None = None,
        *,
        routed_experts: Any = None,
    ) -> OmniRequestOutput | PoolingRequestOutput | None:
        """Create a request output from generation results.

        Creates a RequestOutput or PoolingRequestOutput from the generated
        tokens and accumulated multimodal outputs. Attaches multimodal
        tensors to the completion output if available.

        Args:
            new_token_ids: List of newly generated token IDs
            pooling_output: Optional pooling output tensor
            finish_reason: Optional finish reason indicating why generation stopped
            stop_reason: Optional stop reason (token ID or stop string)
            kv_transfer_params: Optional KV cache transfer parameters
            ec_transfer_params: Optional encoder-cache transfer parameters
                (6th positional, matching upstream RequestState so that
                super().process_outputs() calls do not misroute it).
            routed_experts: Optional MoE routed-expert ids for this step,
                attached to the completion output for generation stages
                (omni-specific keyword; upstream moved this accumulation
                into RequestState.routed_experts_chunks).

        Returns:
            OmniRequestOutput or PoolingRequestOutput if output should be
            emitted (based on finish status and output kind), None otherwise
        """
        # Pooling-only requests should follow base behavior.
        if self.detokenizer is None and pooling_output is not None:
            return super().make_request_output(
                new_token_ids,
                pooling_output,
                finish_reason,
                stop_reason,
                kv_transfer_params,
                ec_transfer_params,
                error=error,
            )

        is_delta = self.output_kind == RequestOutputKind.DELTA
        if is_delta and finish_reason is not None and is_non_final_delta_audio_chunk(self.mm_accumulated, self.mm_type):
            finish_reason = None
            stop_reason = None

        finished = finish_reason is not None
        final_only = self.output_kind == RequestOutputKind.FINAL_ONLY

        if not finished and final_only:
            return None

        # Consolidate accumulated tensors when finishing, or for every
        # CUMULATIVE step so the consumer always sees a single tensor.
        if finished or not is_delta:
            self._consolidate_multimodal_tensors()

        if self.stream_interval > 1 and self.detokenizer is not None:
            # Send output request only when
            # 1. It has finished, or
            # 2. It is the first token, or
            # 3. It has reached the stream interval number of tokens
            if not (
                finished
                or self.sent_tokens_offset == 0
                or self.detokenizer.num_output_tokens() - self.sent_tokens_offset >= self.stream_interval
            ):
                return None

            if self.output_kind == RequestOutputKind.DELTA:
                # Send tokens from the offset in DELTA mode, otherwise all
                # tokens are sent.
                new_token_ids = self.detokenizer.output_token_ids[self.sent_tokens_offset :]
                self.sent_tokens_offset = self.detokenizer.num_output_tokens()

        external_req_id = self.external_req_id
        num_cached_tokens = self.num_cached_tokens
        num_cache_creation_tokens = self.num_cache_creation_tokens

        output = self._new_completion_output(new_token_ids, finish_reason, stop_reason, routed_experts)

        if self.parent_req is None:
            outputs = [output]
        else:
            outputs, finished = self.parent_req.get_outputs(self.request_id, output)
            if not outputs:
                return None
            external_req_id = self.parent_req.external_req_id
            if self.parent_req.num_cached_tokens is not None:
                num_cached_tokens = self.parent_req.num_cached_tokens
                num_cache_creation_tokens = self.parent_req.num_cache_creation_tokens

        return self._new_request_output(
            external_req_id,
            outputs,
            finished,
            kv_transfer_params,
            ec_transfer_params,
            num_cached_tokens=num_cached_tokens,
            num_cache_creation_tokens=num_cache_creation_tokens,
        )

    def _new_completion_output(
        self,
        token_ids: list[int],
        finish_reason: FinishReason | None,
        stop_reason: int | str | None,
        routed_experts: Any = None,
    ) -> MultimodalCompletionOutput | CompletionOutput:
        """Create a completion output with multimodal data attached.

        Returns a MultimodalCompletionOutput when multimodal data has been
        accumulated, otherwise returns the base CompletionOutput.  Snapshots
        the accumulated payload before draining DELTA-mode modality keys so
        that callers receive an immutable view.
        """
        # When there is no detokenizer (generation stages), build a minimal
        # CompletionOutput directly since upstream asserts detokenizer != None.
        if self.detokenizer is None:
            finished = finish_reason is not None
            base_output = CompletionOutput(
                index=self.request_index,
                text="",
                token_ids=token_ids,
                logprobs=None,
                cumulative_logprob=None,
                finish_reason=str(finish_reason) if finished else None,
                stop_reason=stop_reason if finished else None,
                routed_experts=routed_experts,
            )
        else:
            base_output = super()._new_completion_output(token_ids, finish_reason, stop_reason)

        # Always provide cumulative token IDs for inter-stage processors.
        if self.detokenizer is not None:
            base_output.cumulative_token_ids = list(self.detokenizer.output_token_ids)
        else:
            base_output.cumulative_token_ids = list(token_ids)

        # Attach cumulative_text only at the final step for inter-stage use.
        if finish_reason is not None and hasattr(self.detokenizer, "output_text"):
            base_output.cumulative_text = self.detokenizer.output_text

        try:
            if self.mm_accumulated and not self.mm_accumulated.is_empty:
                # Snapshot: copy current tensors/metadata so drain doesn't
                # mutate the payload already handed to the caller.
                # Unflatten dotted keys (e.g. "hidden_states.layer_0") back
                # to nested dicts so downstream consumers (thinker2talker etc.)
                # can access with .get("hidden_states", {}).get("layers", {}).
                merged = {**self.mm_accumulated.tensors, **self.mm_accumulated.metadata}
                nested = unflatten_payload(merged)
                meta = nested.get("meta")
                if isinstance(nested.get("audio"), (torch.Tensor, list)) and (
                    "duplex_audio_chunk_seq" in nested or isinstance(meta, dict) and "duplex_audio_chunk_seq" in meta
                ):
                    # A resident request may receive snapshots from successive accumulators.
                    # Cache epochs describe the vocoder, not the lifetime of this waveform.
                    nested["duplex_audio_buffer_id"] = (self._duplex_audio_generation, self._duplex_audio_drain)
                snapshot = MultimodalPayload.from_dict(nested) or MultimodalPayload()
                kwargs = {f.name: getattr(base_output, f.name) for f in dataclass_fields(CompletionOutput)}
                output = MultimodalCompletionOutput(
                    multimodal_output=snapshot,
                    **kwargs,
                )
                output.cumulative_token_ids = base_output.cumulative_token_ids
                if hasattr(base_output, "cumulative_text"):
                    output.cumulative_text = base_output.cumulative_text

                # DELTA mode: drain modality keys (e.g. audio) so the next
                # step only sees freshly accumulated data for those keys and
                # their client-facing per-chunk metadata.
                if self.output_kind == RequestOutputKind.DELTA:
                    drain_delta_payload(self.mm_accumulated)
                    self._duplex_audio_drain += 1

                return output
        except (RuntimeError, TypeError, AttributeError):
            logger.exception("Error creating MultimodalCompletionOutput")
        return base_output

    def _new_request_output(
        self,
        external_req_id: str,
        outputs: list,
        finished: bool,
        kv_transfer_params: dict[str, Any] | None = None,
        ec_transfer_params: dict[str, Any] | None = None,
        error: RequestError | None = None,
        *,
        num_cached_tokens: int | None = None,
        num_cache_creation_tokens: int | None = None,
    ) -> RequestOutput | PoolingRequestOutput:
        """Create request output, handling no-detokenizer generation stages.

        Upstream asserts ``self.logprobs_processor is not None`` which fails
        for generation stages (talker, code2wav) that have no tokenizer.
        Pooling outputs use upstream construction, including request errors.
        Completion outputs without a logprobs processor are built directly
        with ``prompt_logprobs=None``.
        """
        if num_cached_tokens is None:
            num_cached_tokens = self.num_cached_tokens
        if num_cache_creation_tokens is None:
            num_cache_creation_tokens = self.num_cache_creation_tokens
        if self.logprobs_processor is not None or isinstance(outputs[0], PoolingOutput):
            return super()._new_request_output(
                external_req_id,
                outputs,
                finished,
                kv_transfer_params,
                ec_transfer_params,
                error=error,
                num_cached_tokens=num_cached_tokens,
                num_cache_creation_tokens=num_cache_creation_tokens,
            )

        # No-detokenizer path: build RequestOutput directly.
        prompt_token_ids = self.prompt_token_ids
        if prompt_token_ids is None and self.prompt_embeds is not None:
            prompt_token_ids = [0] * len(self.prompt_embeds)
        if prompt_token_ids is None:
            prompt_token_ids = []

        return RequestOutput(
            request_id=external_req_id,
            lora_request=self.lora_request,
            prompt=self.prompt,
            prompt_token_ids=prompt_token_ids,
            prompt_logprobs=None,
            outputs=outputs,
            finished=finished,
            kv_transfer_params=kv_transfer_params,
            ec_transfer_params=ec_transfer_params,
            num_cached_tokens=num_cached_tokens,
            num_cache_creation_tokens=num_cache_creation_tokens,
            metrics=self.stats,
        )


class MultimodalOutputProcessor(VLLMOutputProcessor):
    """Handles multimodal output processing.

    Captures multimodal outputs from OmniEngineCoreOutput and accumulates
    them as MultimodalPayload in OmniRequestState, before delegating to
    the base vLLM OutputProcessor for text handling.

    The data flow is:
    1. For each EngineCoreOutput with multimodal_output:
       - Capture into OmniRequestState.add_multimodal_tensor()
    2. Base vLLM OutputProcessor handles text detokenization
    3. On finish, _consolidate_multimodal_tensors() concatenates accumulated
       tensors using strategy-based dispatch
    4. _new_completion_output() returns MultimodalCompletionOutput
    """

    def __init__(
        self,
        tokenizer: TokenizerLike | None,
        *,
        collect_stats: bool | None = None,
        stream_interval: int = 1,
        tracing_enabled: bool = False,
        admission_stats: "SharedAdmissionStats | None" = None,
        engine_core_output_type: str | None = None,
        output_modality: OutputModality = OutputModality.TEXT,
        log_stats: bool | None = None,
    ):
        """Initialize the multimodal output processor.

        Args:
            tokenizer: Tokenizer for detokenizing text outputs
            collect_stats: Whether to collect statistics. This is upstream's
                name (vLLM 0.35) for what Omni calls ``log_stats``. At least one
                of the two must be given; an explicit ``collect_stats`` wins and
                conflicting explicit values raise ``ValueError``.
            stream_interval: Stream interval for output generation
            tracing_enabled: Whether request tracing is enabled
            admission_stats: Shared admission-control stats forwarded to the
                base processor (upstream contract).
            engine_core_output_type: Optional output type string (e.g.,
                "image", "audio", "latent", "token_ids"). Converted to OutputModality
                internally. Kept for backward compatibility with
                stage_init_utils.
            output_modality: Type-safe output modality flag. Used to tag
                multimodal outputs with the correct modality key when
                per-output type info is unavailable.
            log_stats: Omni's legacy keyword for ``collect_stats``.
        """
        collect_stats = _resolve_collect_stats(
            collect_stats,
            log_stats,
            owner="MultimodalOutputProcessor",
        )
        super().__init__(
            tokenizer=tokenizer,
            collect_stats=collect_stats,
            stream_interval=stream_interval,
            tracing_enabled=tracing_enabled,
            admission_stats=admission_stats,
        )
        # Convert string-based engine_core_output_type to OutputModality
        if engine_core_output_type is not None:
            self.output_modality = OutputModality.from_string(engine_core_output_type)
        else:
            self.output_modality = output_modality
        self.engine_core_output_type = engine_core_output_type
        self._native_text_metrics_by_request: dict[str, dict[str, Any]] = {}

    def _native_text_metric_record(self, request_id: str) -> dict[str, Any]:
        return self._native_text_metrics_by_request.setdefault(
            request_id,
            {
                "num_generation_tokens": 0,
                "vllm_ttft_ms": 0.0,
                "vllm_tpot_ms": 0.0,
                "vllm_itl_ms": 0.0,
                "vllm_itls_ms": [],
            },
        )

    def pop_native_text_metrics(self, request_id: str) -> dict[str, Any]:
        record = self._native_text_metrics_by_request.pop(request_id, {})
        record.pop(_TPOT_ELAPSED_MS, None)
        record.pop(_TPOT_INTERVALS, None)
        return record

    def abort_requests(self, request_ids, internal: bool) -> list[str]:
        aborted_ids, _outputs = self.abort_requests_collecting_outputs(request_ids, internal=internal)
        return aborted_ids

    def abort_requests_collecting_outputs(
        self,
        request_ids: Iterable[str],
        *,
        internal: bool,
        commit_state: bool = True,
    ) -> tuple[list[str], list[RequestOutput | PoolingRequestOutput]]:
        """Abort requests and return terminal abort outputs with partial tokens.

        Mirrors upstream ``OutputProcessor.abort_requests``, but also returns
        abort ``RequestOutput`` objects when ``queue`` is ``None`` (Omni stage
        pools register OP state without a collector queue).

        Terminal abort outputs use ``RequestOutputKind.CUMULATIVE`` so DELTA
        streaming requests still surface the full prefix generated so far.
        ``new_token_ids`` is the detokenizer prefix: Omni's
        ``make_request_output`` writes that list onto ``CompletionOutput.token_ids``.

        When ``commit_state`` is False, processor mappings stay in place so a
        failed physical EngineCore abort can retry with the same prefix.
        """
        request_ids = list(request_ids)
        if commit_state:
            for request_id in request_ids:
                if internal:
                    req_state = self.request_states.get(request_id)
                    if req_state is not None:
                        self._native_text_metrics_by_request.pop(req_state.external_req_id, None)
                else:
                    self._native_text_metrics_by_request.pop(request_id, None)

        internal_req_ids: list[str] = []
        for request_id in request_ids:
            if internal:
                internal_req_ids.append(request_id)
                if commit_state:
                    if req_state := self.request_states.get(request_id):
                        external_req_id = req_state.external_req_id
                        internal_ids = self.external_req_ids.get(external_req_id)
                        if internal_ids is not None:
                            try:
                                internal_ids.remove(request_id)
                            except ValueError:
                                pass
                            if not internal_ids:
                                self.external_req_ids.pop(external_req_id, None)
            elif commit_state:
                if internal_ids := self.external_req_ids.pop(request_id, []):
                    internal_req_ids.extend(internal_ids)
            else:
                internal_req_ids.extend(self.external_req_ids.get(request_id, []))

        request_ids_to_abort: list[str] = []
        abort_outputs: list[RequestOutput | PoolingRequestOutput] = []
        for request_id in internal_req_ids:
            req_state = (
                self.request_states.pop(request_id, None) if commit_state else self.request_states.get(request_id)
            )
            if req_state is not None:
                if commit_state:
                    self.lora_states.request_finished(request_id, req_state.lora_name)
                request_ids_to_abort.append(request_id)
                original_kind = req_state.output_kind
                req_state.output_kind = RequestOutputKind.CUMULATIVE
                detok = req_state.detokenizer
                new_token_ids = list(detok.output_token_ids) if detok is not None else []
                saved_children = None
                if not commit_state and req_state.parent_req is not None:
                    saved_children = set(req_state.parent_req.child_requests)
                try:
                    request_output = req_state.make_request_output(
                        new_token_ids=new_token_ids,
                        pooling_output=None,
                        finish_reason=FinishReason.ABORT,
                        stop_reason=None,
                        kv_transfer_params=None,
                    )
                finally:
                    req_state.output_kind = original_kind
                    if saved_children is not None and req_state.parent_req is not None:
                        req_state.parent_req.child_requests = saved_children
                if request_output is not None:
                    abort_outputs.append(request_output)
                    if commit_state and req_state.queue is not None:
                        req_state.queue.put(request_output)
                if commit_state:
                    parent_req = req_state.parent_req
                    if parent_req is not None:
                        parent_req.child_requests.discard(request_id)
                        if not parent_req.child_requests:
                            self.parent_requests.pop(parent_req.request_id, None)
            elif parent := self.parent_requests.get(request_id):
                if parent.child_requests:
                    child_reqs = list(parent.child_requests)
                    child_aborted, child_outputs = self.abort_requests_collecting_outputs(
                        child_reqs,
                        internal=True,
                        commit_state=commit_state,
                    )
                    request_ids_to_abort.extend(child_aborted)
                    abort_outputs.extend(child_outputs)
                if commit_state:
                    self.parent_requests.pop(request_id, None)
        if commit_state:
            # Mirrors upstream abort_requests: only a committed abort changed
            # the unfinished-request count that admission control reads.
            self._update_admission_stats()
        return request_ids_to_abort, abort_outputs

    def commit_aborted_request_state(self, request_ids: Iterable[str], *, internal: bool) -> None:
        """Drop processor mappings after a successful physical EngineCore abort."""
        request_ids = list(request_ids)
        for request_id in request_ids:
            if internal:
                req_state = self.request_states.get(request_id)
                if req_state is not None:
                    self._native_text_metrics_by_request.pop(req_state.external_req_id, None)
            else:
                self._native_text_metrics_by_request.pop(request_id, None)

        internal_req_ids: list[str] = []
        for request_id in request_ids:
            if internal:
                internal_req_ids.append(request_id)
                if req_state := self.request_states.get(request_id):
                    external_req_id = req_state.external_req_id
                    internal_ids = self.external_req_ids.get(external_req_id)
                    if internal_ids is not None:
                        try:
                            internal_ids.remove(request_id)
                        except ValueError:
                            pass
                        if not internal_ids:
                            self.external_req_ids.pop(external_req_id, None)
            elif internal_ids := self.external_req_ids.pop(request_id, []):
                internal_req_ids.extend(internal_ids)

        for request_id in internal_req_ids:
            req_state = self.request_states.pop(request_id, None)
            if req_state is not None:
                self.lora_states.request_finished(request_id, req_state.lora_name)
                parent_req = req_state.parent_req
                if parent_req is not None:
                    parent_req.child_requests.discard(request_id)
                    if not parent_req.child_requests:
                        self.parent_requests.pop(parent_req.request_id, None)
            elif parent := self.parent_requests.get(request_id):
                if parent.child_requests:
                    self.commit_aborted_request_state(list(parent.child_requests), internal=True)
                self.parent_requests.pop(request_id, None)
        # The two-phase abort commits its state here, so this is where the
        # admission-control count changes (see abort_requests_collecting_outputs).
        self._update_admission_stats()

    def add_request(
        self,
        request: EngineCoreRequest,
        prompt: str | None,
        parent_req: ParentRequest | None = None,
        request_index: int = 0,
        queue: RequestOutputCollector | None = None,
    ) -> None:
        """Add a new request to be processed.

        Creates an OmniRequestState for the request and registers it
        for output processing.

        Args:
            request: Engine core request to add
            prompt: Optional prompt string for the request
            parent_req: Optional parent request for parallel sampling
            request_index: Index of the request in the batch
            queue: Optional queue for collecting outputs

        Raises:
            ValueError: If the request ID is already registered
        """
        request_id = request.request_id
        req_state = self.request_states.get(request_id)
        if req_state is not None:
            self._update_streaming_request_state(req_state, request, prompt)
            return

        # vLLM 0.34 transports EngineCoreRequest.prompt_token_ids as an int32
        # ndarray. Its detokenizer evaluates this field with ``or`` before the
        # OmniRequestState constructor can normalize it, which is ambiguous for
        # multi-token NumPy arrays. Convert at the output-processor boundary.
        if isinstance(request.prompt_token_ids, np.ndarray):
            request.prompt_token_ids = request.prompt_token_ids.tolist()

        req_state = OmniRequestState.from_new_request(
            tokenizer=self.tokenizer,
            request=request,
            prompt=prompt,
            parent_req=parent_req,
            request_index=request_index,
            queue=queue,
            collect_stats=self.collect_stats,
            stream_interval=self.stream_interval,
        )
        cast(OmniRequestState, req_state).is_pooling_request = request.pooling_params is not None
        self.request_states[request_id] = req_state
        if parent_req:
            self.parent_requests[parent_req.request_id] = parent_req
        self.external_req_ids[req_state.external_req_id].append(request_id)
        # Upstream's add_request/abort/finish all republish the unfinished count
        # for admission control; this override replaces add_request, so it has to
        # keep that invariant (a no-op when no admission_stats was passed).
        self._update_admission_stats()

    def remove_request(self, request_id: str) -> None:
        """Rollback one previously registered request if it was never submitted."""
        req_state = self.request_states.pop(request_id, None)
        if req_state is None:
            return

        external_req_id = getattr(req_state, "external_req_id", None)
        if external_req_id is not None:
            self._native_text_metrics_by_request.pop(external_req_id, None)
            request_ids = self.external_req_ids.get(external_req_id)
            if request_ids is not None:
                self.external_req_ids[external_req_id] = [rid for rid in request_ids if rid != request_id]
                if not self.external_req_ids[external_req_id]:
                    self.external_req_ids.pop(external_req_id, None)

        parent_req = getattr(req_state, "parent_req", None)
        if parent_req is not None:
            self.parent_requests.pop(parent_req.request_id, None)
        self._update_admission_stats()

    @staticmethod
    def _packed_row_span(packed_logprobs: LogprobsLists, output_idx: int) -> tuple[int, int] | None:
        """Row range that ``packed_logprobs`` holds for batch position ``output_idx``.

        Mirrors ``LogprobsLists.slice_request``: with ``cu_num_generated_tokens``
        the start comes from the cumulative table and the end from the next entry
        (or the row count, for the last output); without it the carrier holds
        exactly one row per output, so position ``i`` is row ``i``. Returns
        ``None`` when the carrier does not cover that position, and an empty
        span for outputs the scheduler gathered no logprobs for (upstream's
        ``gather_requests`` gives those a zero-length slice).
        """
        num_rows = len(packed_logprobs.logprobs)
        cu = packed_logprobs.cu_num_generated_tokens
        if cu is None:
            if not 0 <= output_idx < num_rows:
                return None
            return output_idx, output_idx + 1
        if not 0 <= output_idx < len(cu):
            return None
        start = int(cu[output_idx])
        end = int(cu[output_idx + 1]) if output_idx + 1 < len(cu) else num_rows
        return start, max(start, min(end, num_rows))

    @classmethod
    def _align_packed_logprobs(
        cls,
        outputs: list[EngineCoreOutput],
        original_indices: list[int],
        packed_logprobs: LogprobsLists | None,
        first_output_idx: int,
    ) -> tuple[LogprobsLists | None, int]:
        """Align a batch logprobs carrier with the subset delegated upstream.

        Upstream indexes ``packed_logprobs`` by the output's position in the
        batch the scheduler gathered it for (``first_output_idx + i``, see
        ``Scheduler.update_from_output`` -> ``LogprobsLists.gather_requests``).
        This class hands only part of that batch to
        ``super().process_outputs`` -- multimodal-only and admission-error
        outputs are peeled off first -- so the delegated positions no longer
        match. ``original_indices`` carries each delegated output's position in
        the incoming batch, captured *before* filtering, and is what the rows
        are selected by here.

        Returns ``(carrier, first_output_idx_for_super)``:

        * Unpartitioned batch, no legacy rows: upstream's own carrier and
          offset, untouched, so the common path behaves exactly like upstream.
        * Partitioned batch: a carrier re-gathered through upstream's
          ``gather_requests``, indexed by the delegated position, with offset 0.
        * Outputs whose rows only exist on Omni's per-output ``new_logprobs``
          (upstream's ``LogprobsProcessor`` no longer reads that field, having
          moved to ``EngineCoreOutputs.packed_logprobs``): a carrier
          concatenated from both sources, with offset 0.
        * No rows from either source: ``(None, 0)``, i.e. upstream's
          no-logprobs behavior; the offset is unused when the carrier is None.
        """
        assert len(original_indices) == len(outputs)

        # Rows per delegated position, as a gather plan for the packed carrier
        # (upstream's ``(output_idx, req_idx, num_positions)`` triples) plus
        # already-materialized arrays, which the mixed path concatenates.
        plan: list[tuple[int, int, int]] = []
        rows_by_position: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        has_legacy_rows = False

        for position, (original_idx, eco) in enumerate(zip(original_indices, outputs)):
            span = None if packed_logprobs is None else cls._packed_row_span(packed_logprobs, original_idx)
            if span is not None and span[1] > span[0]:
                start, end = span
                plan.append((position, original_idx, end - start))
                rows_by_position[position] = (
                    packed_logprobs.logprob_token_ids[start:end],  # type: ignore[union-attr]
                    packed_logprobs.logprobs[start:end],  # type: ignore[union-attr]
                    packed_logprobs.sampled_token_ranks[start:end],  # type: ignore[union-attr]
                )
                continue
            # Nothing packed for this output: fall back to Omni's carrier.
            rows = _logprobs_rows(getattr(eco, "new_logprobs", None))
            if rows is not None and rows[0].shape[0] > 0:
                rows_by_position[position] = rows
                has_legacy_rows = True

        if (
            packed_logprobs is not None
            and not has_legacy_rows
            and original_indices == list(range(first_output_idx, first_output_idx + len(outputs)))
        ):
            # Nothing was filtered out, so upstream's own indexing already
            # holds: forward its carrier and offset untouched.
            return packed_logprobs, first_output_idx

        if not rows_by_position:
            return None, 0

        if not has_legacy_rows:
            assert packed_logprobs is not None
            return packed_logprobs.gather_requests(plan, len(outputs)), 0

        return cls._concat_packed_logprobs(rows_by_position, len(outputs)), 0

    @staticmethod
    def _concat_packed_logprobs(
        rows_by_position: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
        num_outputs: int,
    ) -> LogprobsLists | None:
        """Concatenate per-output rows into one carrier indexed by position.

        ``cu_num_generated_tokens`` gets one cumulative start per delegated
        output, including the outputs with no rows (they end up with a
        zero-length slice, as in ``gather_requests``), so
        ``LogprobsLists.slice_request(position)`` yields that output's rows.

        A carrier holds one logprobs width, but the outputs in one batch may
        have been sampled with different ``max_num_logprobs`` (Omni's legacy
        per-output rows in particular are gathered per stage). Narrower rows
        are therefore right-padded out to the widest row in the batch with
        upstream's sampling placeholders -- ``PLACEHOLDER_TOKEN_ID`` for token
        ids, ``-inf`` for logprobs -- instead of being dropped. Padding only
        appends columns: the original columns keep their positions and values,
        and a request reads just its own leading ``num_logprobs + 1`` of them
        (``LogprobsProcessor._update_sample_logprobs``), so the padding is
        never consumed. The exception is a request that asked for *all*
        logprobs (``num_logprobs == -1``), which reads the full row width; it
        then sees the trailing placeholders, which is why they are the values
        upstream already uses for "no candidate here" rather than real ids.

        Rows that cannot be padded coherently -- not 2-D, or with token-id,
        logprob and rank arrays that disagree on shape -- are still dropped
        with a warning rather than concatenated into misaligned columns.
        """
        token_ids: list[np.ndarray] = []
        logprobs: list[np.ndarray] = []
        ranks: list[np.ndarray] = []
        starts: list[int] = []
        total_rows = 0
        dropped = 0

        # Pass 1: keep the rows that can be concatenated and find the width to
        # pad them all to.
        valid: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        width = 0
        for position, rows in rows_by_position.items():
            row_token_ids, row_logprobs, row_ranks = rows
            if (
                row_token_ids.ndim != 2
                or row_logprobs.shape != row_token_ids.shape
                or row_ranks.ndim != 1
                or row_ranks.shape[0] != row_token_ids.shape[0]
            ):
                dropped += 1
                continue
            valid[position] = rows
            width = max(width, int(row_token_ids.shape[1]))

        # Pass 2: concatenate in position order, padding the narrow rows.
        for position in range(num_outputs):
            starts.append(total_rows)
            entry = valid.get(position)
            if entry is None:
                continue
            token_ids.append(_pad_logprob_columns(entry[0], width, _LOGPROB_PAD_TOKEN_ID))
            logprobs.append(_pad_logprob_columns(entry[1], width, _LOGPROB_PAD_VALUE))
            ranks.append(entry[2])
            total_rows += int(entry[0].shape[0])

        if dropped:
            logger.warning_once(
                "Dropping sample logprobs for %d output(s) whose logprobs rows are malformed",
                dropped,
            )
        if not token_ids:
            return None
        return LogprobsLists(
            np.concatenate(token_ids, axis=0),
            np.concatenate(logprobs, axis=0),
            np.concatenate(ranks, axis=0),
            starts,
        )

    def process_outputs(
        self,
        engine_core_outputs: list[EngineCoreOutput],
        engine_core_timestamp: float | None = None,
        iteration_stats: IterationStats | None = None,
        weight_version: str | None = None,
        packed_logprobs: LogprobsLists | None = None,
        first_output_idx: int = 0,
    ) -> OutputProcessorOutput:
        default_mm_type = _modality_to_type_string(self.output_modality)

        # Separate outputs that upstream can handle (has detokenizer or
        # pooling) from multimodal-only outputs (no detokenizer, no pooling)
        # that would trigger upstream's `assert detokenizer is not None`.
        upstream_outputs: list[EngineCoreOutput] = []
        # Position of each delegated output in ``engine_core_outputs``, in the
        # caller's numbering, captured before filtering: it is what indexes
        # ``packed_logprobs``. See ``_align_packed_logprobs``.
        upstream_original_indices: list[int] = []
        mm_only_outputs: list[EngineCoreOutput] = []
        admission_outputs: list[OmniRequestOutput] = []
        admission_aborts: list[str] = []

        for original_idx, eco in enumerate(engine_core_outputs, first_output_idx):
            req_state = self.request_states.get(eco.request_id)
            if req_state is None:
                continue

            # Paused-engine and other pre-execution failures ship RequestError
            # and nothing was run. StagePool registers queue=None, so upstream's
            # queue.put short-circuit does not run here or in super(). Key on
            # error, not finish_reason: pooling cache misses use ERROR with
            # error is None and must stay on the normal path. weight_version is
            # forwarded only into super(), which is the detokenizer path.
            error = getattr(eco, "error", None)
            if error is not None:
                if req_state.queue is not None:
                    req_state.queue.put(error.to_exception())
                else:
                    message = getattr(error, "message", None)
                    code = getattr(error, "code", None)
                    external_id = getattr(req_state, "external_req_id", None) or eco.request_id
                    admission_outputs.append(
                        OmniRequestOutput.from_error(
                            external_id,
                            message if isinstance(message, str) and message else str(error),
                            error_type=code if isinstance(code, str) else None,
                        )
                    )
                if req_state.streaming_input:
                    admission_aborts.append(eco.request_id)
                self._finish_request(req_state)
                continue

            # Accumulate multimodal tensors regardless of path.
            if isinstance(req_state, OmniRequestState):
                mm_type = getattr(eco, "output_type", None) or default_mm_type

                if getattr(eco, "skip_generation", False) is True:
                    req_state.mm_accumulated.metadata["skip_generation"] = True
                mm_output = getattr(eco, "multimodal_output", None)
                if mm_output is not None:
                    req_state.add_multimodal_tensor(mm_output, mm_type)

                # Omni AR stages carry model payloads alongside text tokens in
                # pooling_output. Preserve the payload, then clear the field so
                # upstream still runs the normal detokenization path.
                if eco.pooling_output is not None and req_state.detokenizer is not None:
                    # MRV2 can expose the same AR payload through both fields.
                    # The explicit multimodal field is authoritative; pooling
                    # is only its compatibility carrier, not a second chunk.
                    if mm_output is None:
                        req_state.add_multimodal_tensor(eco.pooling_output, mm_type)
                    else:
                        _warn_on_dropped_pooling_keys(eco.pooling_output, mm_output)
                    eco.pooling_output = None

            # Native pooling cache-miss errors carry no tensor. Upstream
            # synthesizes their empty pooling output and structured error.
            pooling_cache_miss = (
                isinstance(req_state, OmniRequestState)
                and req_state.is_pooling_request
                and eco.finish_reason == FinishReason.ERROR
                and bool(eco.mm_cache_miss_hashes)
            )
            # Other outputs without a detokenizer or pooling tensor must stay
            # local to avoid upstream's assert on detokenizer.
            if req_state.detokenizer is None and eco.pooling_output is None and not pooling_cache_miss:
                mm_only_outputs.append(eco)
            else:
                upstream_outputs.append(eco)
                upstream_original_indices.append(original_idx)

        # Handle multimodal-only outputs (generation stages) locally.
        mm_request_outputs, mm_reqs_to_abort = self._process_mm_only_outputs(
            mm_only_outputs,
            engine_core_timestamp=engine_core_timestamp,
            iteration_stats=iteration_stats,
        )

        # Delegate text/pooling outputs to upstream. When the batch was
        # partitioned above, the delegated subset is re-indexed from 0 and its
        # logprobs carrier is re-gathered to match; an unpartitioned batch is
        # forwarded with upstream's own carrier and offset.
        subset_packed_logprobs, subset_first_output_idx = self._align_packed_logprobs(
            upstream_outputs,
            upstream_original_indices,
            packed_logprobs,
            first_output_idx,
        )
        upstream_processed = super().process_outputs(
            upstream_outputs,
            engine_core_timestamp=engine_core_timestamp,
            iteration_stats=iteration_stats,
            weight_version=weight_version,
            packed_logprobs=subset_packed_logprobs,
            first_output_idx=subset_first_output_idx,
        )
        return OutputProcessorOutput(
            request_outputs=admission_outputs + mm_request_outputs + upstream_processed.request_outputs,
            reqs_to_abort=admission_aborts + mm_reqs_to_abort + upstream_processed.reqs_to_abort,
        )

    def _process_mm_only_outputs(
        self,
        engine_core_outputs: list[EngineCoreOutput],
        *,
        engine_core_timestamp: float | None = None,
        iteration_stats: IterationStats | None = None,
    ) -> tuple[list[OmniRequestOutput | PoolingRequestOutput], list[str]]:
        """Handle outputs from generation stages that have no detokenizer.

        These cannot go through upstream process_outputs because it asserts
        detokenizer is not None when pooling_output is None.
        """
        request_outputs: list[OmniRequestOutput | PoolingRequestOutput] = []
        reqs_to_abort: list[str] = []
        for eco in engine_core_outputs:
            req_state = self.request_states.get(eco.request_id)
            if req_state is None or not isinstance(req_state, OmniRequestState):
                continue

            self._update_stats_from_output(
                req_state,
                eco,
                engine_core_timestamp,
                iteration_stats,
            )

            new_token_ids = eco.new_token_ids
            finish_reason = eco.finish_reason
            stop_reason = eco.stop_reason
            kv_transfer_params = eco.kv_transfer_params
            ec_transfer_params = eco.ec_transfer_params
            routed_experts = eco.routed_experts
            prefill_stats = getattr(eco, "prefill_stats", None)
            if prefill_stats is not None:
                req_state.num_cached_tokens = prefill_stats.num_cached_tokens
                req_state.num_cache_creation_tokens = prefill_stats.num_cache_creation_tokens
            req_state.is_prefilling = False

            is_non_final_audio_chunk = (
                finish_reason is not None
                and req_state.output_kind == RequestOutputKind.DELTA
                and is_non_final_delta_audio_chunk(req_state.mm_accumulated, req_state.mm_type)
            )
            if request_output := req_state.make_request_output(
                new_token_ids,
                None,  # pooling_output
                finish_reason,
                stop_reason,
                kv_transfer_params,
                ec_transfer_params,
                routed_experts=routed_experts,
            ):
                if req_state.queue is not None:
                    req_state.queue.put(request_output)
                else:
                    request_outputs.append(request_output)

            is_segment_finished = bool(getattr(eco, "is_segment_finished", False))
            if finish_reason is not None and not is_segment_finished and not is_non_final_audio_chunk:
                self._finish_request(req_state)
                if not getattr(eco, "finished", True):
                    reqs_to_abort.append(eco.request_id)
                self._update_stats_from_finished(
                    req_state,
                    finish_reason,
                    iteration_stats,
                )
                if self.tracing_enabled:
                    self.do_tracing(eco, req_state, iteration_stats)

        return request_outputs, reqs_to_abort

    def _update_stats_from_output(
        self,
        req_state: RequestState,
        engine_core_output: EngineCoreOutput,
        engine_core_timestamp: float | None,
        iteration_stats: IterationStats | None,
    ):
        was_prefilling = req_state.is_prefilling
        native_stats = req_state.native_text_stats if isinstance(req_state, OmniRequestState) else None
        previous_last_token_ts = native_stats.last_token_ts if native_stats is not None else 0.0
        previous_num_generation_tokens = int(native_stats.num_generation_tokens) if native_stats is not None else 0

        # NOTE: We pass ``None`` for  *iteration_stats* to the parent so that
        # the upstream's ``_update_stats_from_output`` logs stats via its own
        # ``RequestStateStats`` (req_state.stats) without touching the omni
        # ``IterationStats`` object.  Below we re-apply the same update using
        # *native_stats* (the omni-specific ``RequestStateStats`` attached to
        # ``OmniRequestState``), which correctly feeds the omni metrics path.
        # If the upstream adds new logic in ``_update_stats_from_output`` (e.g.
        # additional stat fields), this override must be kept in sync.
        super()._update_stats_from_output(
            req_state,
            engine_core_output,
            engine_core_timestamp,
            None,
        )

        reported_count = getattr(engine_core_output, "num_generation_tokens", None)
        if isinstance(reported_count, int) and not isinstance(reported_count, bool) and reported_count >= 0:
            self._native_text_metric_record(req_state.external_req_id)["num_generation_tokens"] = reported_count

        if iteration_stats is None or engine_core_timestamp is None or native_stats is None:
            return

        is_coalesced = getattr(engine_core_output, "is_coalesced", False) is True
        num_itls_before = len(iteration_stats.inter_token_latencies_iter) if is_coalesced else 0
        iteration_stats.update_from_output(
            engine_core_output,
            engine_core_timestamp,
            was_prefilling,
            native_stats,
            self.lora_states,
            req_state.lora_name,
        )
        if is_coalesced:
            # Keep all upstream state updates, but not the batched interval as one ITL.
            del iteration_stats.inter_token_latencies_iter[num_itls_before:]
        record = self._native_text_metric_record(req_state.external_req_id)
        record["num_generation_tokens"] = (
            reported_count
            if isinstance(reported_count, int) and not isinstance(reported_count, bool) and reported_count >= 0
            else int(native_stats.num_generation_tokens)
        )
        if was_prefilling:
            record["vllm_ttft_ms"] = max(float(native_stats.first_token_latency) * 1000.0, 0.0)
            return

        if previous_last_token_ts > 0:
            itl_ms = max((engine_core_timestamp - previous_last_token_ts) * 1000.0, 0.0)
            if not is_coalesced:
                itls_ms = record.setdefault("vllm_itls_ms", [])
                itls_ms.append(itl_ms)
                record["vllm_itl_ms"] = sum(itls_ms) / float(len(itls_ms))
            _accumulate_segment_tpot(
                record,
                elapsed_ms=itl_ms,
                new_tokens=max(int(native_stats.num_generation_tokens) - previous_num_generation_tokens, 0),
            )
        elif not record["vllm_itls_ms"]:
            record["vllm_tpot_ms"] = _mean_time_per_output_token_ms(native_stats)

    def _update_stats_from_finished(
        self,
        req_state: RequestState,
        finish_reason: FinishReason | None,
        iteration_stats: IterationStats | None,
    ):
        native_stats = req_state.native_text_stats if isinstance(req_state, OmniRequestState) else None
        if native_stats is None:
            # A plain upstream state has no native stats to feed, so upstream
            # owns the whole accounting for it, iteration stats included.
            if finish_reason is not None:
                super()._update_stats_from_finished(req_state, finish_reason, iteration_stats)
            return

        if iteration_stats is None or finish_reason is None:
            # Upstream returns before touching anything in this case too.
            return

        # Upstream records watermark status on the per-request stats. Native
        # text stats track segment timing separately and reset on streaming
        # updates, so restore the request flags before counting completions.
        if req_state.stats is not None:
            native_stats.is_watermarked = req_state.stats.is_watermarked
            native_stats.is_watermark_skipped = req_state.stats.is_watermark_skipped

        iteration_stats.update_from_finished_request(
            finish_reason=finish_reason,
            request_id=req_state.external_req_id,
            num_prompt_tokens=req_state.prompt_len,
            max_tokens_param=req_state.max_tokens_param,
            req_stats=native_stats,
            num_cached_tokens=req_state.num_cached_tokens,
        )
        # The finished-request record above is built from *native_stats*, which
        # is why upstream's ``_update_stats_from_finished`` is not called with
        # these ``iteration_stats``: it would append a second record, built from
        # the (never updated) ``req_state.stats``. The rest of what upstream
        # does on finish is not tied to that record, so it is replayed here:
        # releasing the request's LoRA slot and folding its token count into the
        # parent request's n>1 aggregate. Both run exactly once per finished
        # request, after ``_finish_request`` removed it from its parent, as in
        # upstream's ``process_outputs``.
        self.lora_states.request_finished(req_state.request_id, req_state.lora_name)
        ParentRequest.observe_finished_request(
            req_state.parent_req,
            iteration_stats,
            native_stats.num_generation_tokens,
        )
        self._native_text_metric_record(req_state.external_req_id).update(_native_phase_metrics(native_stats))
        if not iteration_stats.finished_requests:
            return

        finished_request = iteration_stats.finished_requests[-1]
        if finished_request.request_id != req_state.external_req_id:
            return
        finished_tpot_ms = float(finished_request.mean_time_per_output_token) * 1000.0
        record = self._native_text_metric_record(req_state.external_req_id)
        if finished_tpot_ms > 0 and not record.get("vllm_itls_ms"):
            record["vllm_tpot_ms"] = finished_tpot_ms
