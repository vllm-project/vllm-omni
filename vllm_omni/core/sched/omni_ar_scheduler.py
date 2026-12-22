# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import inspect
import math
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, TypedDict, cast

import numpy as np
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.logger import init_logger
from vllm.sampling_params import SamplingType
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.core.sched.async_scheduler import AsyncScheduler as AsyncVLLMScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import RequestQueue, create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler as VLLMScheduler
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.metrics.perf import PerfStats
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.spec_decode.metrics import SpecDecodingStats

from vllm_omni.core.sched.dtps_scheduler import _DEFAULT_DIT_LOAD_THRESHOLD, DTPSScheduler
from vllm_omni.core.sched.duplex_stage_work import perf_chunk_from_buffer, set_request_perf_chunk
from vllm_omni.core.sched.fast_allocate import install_decode_allocate_fast_path
from vllm_omni.core.sched.omni_scheduler_mixin import (
    OmniSchedulerMixin,
    _request_finishes_on_next_stop,
)
from vllm_omni.core.sched.output import OmniCachedRequestData, OmniChunkCommit, OmniNewRequestData
from vllm_omni.core.sched.preemption_reserve import PreemptionReserve, install_preemption_reserve
from vllm_omni.core.sched.seeded_isolation import isolation_plan, request_is_seeded
from vllm_omni.core.sched.utils import (
    free_kv_blocks_in_physical_order,
)
from vllm_omni.core.sched.utils import (
    streaming_update_replaces_prompt as _streaming_update_replaces_prompt,
)
from vllm_omni.core.sched.window_policy import SchedulerWindowPolicy
from vllm_omni.distributed.omni_connectors.utils.config import stage_sends_async_output
from vllm_omni.engine import CONTEXT_LENGTH_EXCEEDED, AdditionalInformationPayload, OmniEngineCoreOutput
from vllm_omni.engine.dit_load_state import DitLoadSnapshot
from vllm_omni.engine.messages import TextInputUpdate
from vllm_omni.engine.pd_continuation import (
    PD_RNG_STATE_KEY,
    is_pd_prefill_params,
    needs_pd_rng_state,
    prepend_initial_output,
)
from vllm_omni.engine.serialization import (
    deserialize_additional_information,
    request_needs_downstream_stage,
)
from vllm_omni.model_executor.models.minicpmo_4_5.talker_kstep_contract import CONTINUE_TOKEN_ID
from vllm_omni.worker_v2.ngram_adapter import is_thinker_ngram, use_scheduler_ngram

logger = init_logger(__name__)

_TEXT_INPUT_WAIT_TIMEOUT_SECONDS = 10.0


class _ChunkSaveKwargs(TypedDict, total=False):
    new_token_ids: list[int]
    confirmed_num_computed_tokens: int | None
    duplex_perf_chunk: tuple[int, int]
    segment_generation: int | None
    force_request_finished: bool


def _segment_generation_of(request: Request) -> int | None:
    """Scheduler segment identity for this poll, if the request carries one."""
    raw = getattr(request, "_omni_segment_generation", None)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw


def _enqueue_last_sentence_chunk(
    scheduler: OmniSchedulerMixin,
    request: Request,
    inter_stage_output: dict[str, Any] | None,
    scheduler_output: SchedulerOutput,
    req_id: str,
    *,
    is_segment_finished: bool,
    new_token_ids: list[int],
    confirmed_num_computed_tokens: int | None,
) -> None:
    """Enqueue the last-sentence vocoder chunk before ``_free_request``.

    Saving after free drops that chunk; Code2Wav then parks on the last
    segment until the client times out. Immediate ``save_async``, not
    ``batch_saves``: the batch flush runs after the caller loop.
    """
    adapter = scheduler.chunk_transfer_adapter
    if adapter is None:
        return
    save_kwargs: _ChunkSaveKwargs = {
        "new_token_ids": new_token_ids,
        "confirmed_num_computed_tokens": confirmed_num_computed_tokens,
        "force_request_finished": True,
    }
    perf_chunk = OmniSchedulerMixin._duplex_step_chunk(scheduler, scheduler_output, req_id)
    if isinstance(perf_chunk, tuple):
        save_kwargs["duplex_perf_chunk"] = perf_chunk
    adapter.save_async(
        inter_stage_output,
        request,
        is_segment_finished,
        **save_kwargs,
    )


_NON_TRANSFERABLE_FINISH_STATUSES = frozenset(
    {
        RequestStatus.FINISHED_ABORTED,
        RequestStatus.FINISHED_ERROR,
        RequestStatus.FINISHED_IGNORED,
    }
)


def _should_emit_engine_output(
    model_config: Any,
    *,
    stopped: bool,
    has_control: bool,
) -> bool:
    if stopped or has_control:
        return True
    return not (
        bool(getattr(model_config, "async_chunk", False))
        and not bool(getattr(model_config, "final_output", False))
        # Only suppress per-step IPC on stages that stream async outputs over a
        # connector (e.g. Talker). Orchestrator-fed stages (e.g. Stage-0 ASR)
        # still need their intermediate tokens to reach OutputProcessor.
        and stage_sends_async_output(model_config)
    )


@dataclass
class _MiniCPMO45TerminalRow:
    """A length stop held open until a draft-free forward consumes its final token."""

    status: RequestStatus
    stop_reason: int | str | None
    position: int
    token_id: int
    # Set only after an emitted output ended at this position's own row (same token id).
    row_emitted: bool = False


# A held request is never decode-eligible during that schedule() call.
_HELD_DECODE_STEP = sys.maxsize


def _num_generation_tokens(request: Request) -> int:
    output_token_ids: Any = getattr(request, "output_token_ids", None)
    if output_token_ids is None:
        output_token_ids = getattr(request, "_output_token_ids", ())
    return len(output_token_ids)


def _holds_payloadless_outputs(model_config: object) -> bool:
    """Whether a final audio stage may fold token-only steps into its next output.

    Such a stage streams audio through ``multimodal_output``; its codec tokens
    are not client-visible. Steps that sampled a token but produced no audio
    then only cost serialization, IPC and per-output API work.
    """
    # OmniModelConfig fields; a plain vLLM ModelConfig has neither.
    return bool(getattr(model_config, "final_output", False)) and (
        getattr(model_config, "engine_output_type", None) == "audio"
    )


class SampledLogprobContractError(RuntimeError):
    """The model runner returned unusable sampled-token logprobs."""


def _slice_sampled_logprobs(logprobs: Any, req_index: int, sampled_token_ids: list[int]) -> Any:
    """Slice and validate the sampled-token logprobs for one AR request."""
    if logprobs is None:
        raise SampledLogprobContractError("AR logprobs were requested, but the model runner returned none")

    sliced = logprobs.slice_request(req_index, len(sampled_token_ids))
    token_rows = np.asarray(sliced.logprob_token_ids)
    value_rows = np.asarray(sliced.logprobs)
    expected_rows = len(sampled_token_ids)

    if token_rows.ndim != 2 or value_rows.ndim != 2:
        raise SampledLogprobContractError(
            "AR sampled-token logprobs must be rank-2 arrays, "
            f"got token_ids={token_rows.shape} logprobs={value_rows.shape}"
        )
    if token_rows.shape[0] != expected_rows or value_rows.shape[0] != expected_rows:
        raise SampledLogprobContractError(
            "AR sampled-token logprob row count does not match generated tokens: "
            f"tokens={expected_rows} token_id_rows={token_rows.shape[0]} "
            f"logprob_rows={value_rows.shape[0]}"
        )
    if expected_rows == 0:
        return sliced
    if token_rows.shape[1] == 0 or value_rows.shape[1] == 0:
        raise SampledLogprobContractError("AR sampled-token logprob rows are empty")

    sampled = np.asarray(sampled_token_ids)
    if not np.array_equal(token_rows[:, 0], sampled):
        mismatch = np.flatnonzero(token_rows[:, 0] != sampled)
        first = int(mismatch[0])
        raise SampledLogprobContractError(
            "AR sampled-token logprobs are misaligned: "
            f"row={first} generated_token={int(sampled[first])} "
            f"logprob_token={int(token_rows[first, 0])}"
        )
    if not np.isfinite(value_rows[:, 0]).all():
        bad_rows = np.flatnonzero(~np.isfinite(value_rows[:, 0])).tolist()
        raise SampledLogprobContractError(f"AR sampled-token logprobs contain non-finite values at rows {bad_rows}")
    return sliced


@dataclass
class _SeededIsolationStep:
    """Queue surgery applied for one scheduling step of the seeded policy."""

    limit: int
    deferred: bool
    drain: bool
    solo: bool
    saved_queues: tuple | None
    unit_origins: list


def _ensure_pd_transfer_state(scheduler: Any) -> None:
    """Initialize PD-only state for partially constructed schedulers.

    Production instances set these in ``__init__``; a few upstream tests build
    a scheduler via ``__new__`` to exercise only upstream scheduling. Lazily
    filling the defaults keeps PD state from leaking into those non-PD paths.
    """
    defaults: dict[str, Any] = {
        "requests_needing_kv_transfer": {},
        "waiting_for_transfer_free": set(),
        "active_kv_transfers": set(),
        "pending_stop_after_extraction": set(),
        "transfer_triggered_requests": set(),
        "_omits_kv_transfer_cache": {},
        "_kv_wait_start_ts": {},
        "_pd_completed_outputs": [],
    }
    for name, value in defaults.items():
        if not hasattr(scheduler, name):
            setattr(scheduler, name, value)


class OmniARScheduler(OmniSchedulerMixin, VLLMScheduler):
    """Synchronous AutoRegressive scheduler for vLLM-Omni. This class is also
    used as a base class for the OmniARAsyncScheduler and holds most of the
    core scheduling logic.
    """

    waiting: RequestQueue
    kv_holding_waiting: RequestQueue
    max_num_active_reqs: int
    max_num_running_reqs: int
    max_num_scheduled_tokens: int

    _dtps: DTPSScheduler | None = None

    def reset_prefix_cache(self, reset_running_requests: bool = False, reset_connector: bool = False) -> bool:
        model_config = self.vllm_config.model_config
        if (
            reset_running_requests
            and self.running
            and not getattr(model_config, "supports_running_prefix_cache_reset", True)
        ):
            # Reset preempts and resumes in the same step while discarding
            # in-flight tokens. The stateful codec and queued PCM have already
            # consumed those frames and cannot roll back to that boundary.
            logger.warning(
                "This stage cannot reset running requests; wait for "
                "completion or abort them before resetting the prefix cache."
            )
            return False
        if reset_running_requests and self._preemption_reserve is not None:
            self._preemption_reserve.on_reset(self.running)
        return super().reset_prefix_cache(reset_running_requests, reset_connector)

    _window_policy: SchedulerWindowPolicy | None = None
    _preemption_reserve: PreemptionReserve | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        policy_path = getattr(self.vllm_config.model_config, "scheduler_window_policy", None)
        if isinstance(policy_path, str) and policy_path:
            self._window_policy = resolve_obj_by_qualname(policy_path)()
        self._thinker_ngram = is_thinker_ngram(self.vllm_config)
        self._scheduler_ngram: Callable[..., np.ndarray] | None = None
        if use_scheduler_ngram(self.vllm_config):
            from vllm_omni.core.sched.ngram_lookup import find_longest_matched_ngram_and_propose_tokens

            self._scheduler_ngram = find_longest_matched_ngram_and_propose_tokens
            self._ngram_min = self.vllm_config.speculative_config.prompt_lookup_min
            self._ngram_max = self.vllm_config.speculative_config.prompt_lookup_max
            # Compile the lookup before serving the first request.
            self._scheduler_ngram(
                np.zeros(2, dtype=np.int32), self._ngram_min, self._ngram_max, self.max_model_len, self.num_spec_tokens
            )
            logger.info("MiniCPM-o Thinker MRv2 uses scheduler-side Ngram.")
        self._dtps: DTPSScheduler | None = None
        self._init_dtps_scheduler()
        from vllm_omni.core.sched.hybrid_checkpoint import HybridCheckpointCoordinator

        max_ckpt_slots = int(getattr(self.vllm_config.scheduler_config, "max_num_seqs", 64)) * 2
        self._hybrid_checkpoint_coordinator = HybridCheckpointCoordinator(max_slots=max_ckpt_slots)
        # Track requests that need KV cache transfer when finished
        # Value is {"seq_len": int, "block_ids": list[int]}
        self.requests_needing_kv_transfer: dict[str, dict[str, Any]] = {}

        # Track requests waiting for KV transfer (blocks not freed yet)
        self.waiting_for_transfer_free: set[str] = set()

        # Track ACTIVE transfers (submitted to runner but not yet acked via kv_extracted_req_ids)
        self.active_kv_transfers: set[str] = set()

        # Requests marked for deferred stop: keep running until KV extraction
        # completes so that kv_ready can be emitted while the request is still
        # alive.  Stopped on the first scheduler step after extraction ack.
        self.pending_stop_after_extraction: set[str] = set()

        self.finished_req_ids_dict = defaultdict(set)

        # [Omni] Pre-parse KV transfer criteria
        self._omni_kv_config = getattr(self.vllm_config.model_config, "omni_kv_config", None)
        self.kv_transfer_criteria = self._get_kv_transfer_criteria()

        # Track requests that have already triggered prefill transfer to avoid duplicates
        self.transfer_triggered_requests: set[str] = set()

        # Cache per-request flags to avoid repeated deserialization of
        # additional_information. Value is (payload_id, is_stage_zero_final,
        # force_kv_transfer); payload_id invalidates the entry when the
        # object is replaced.
        self._omits_kv_transfer_cache: dict[str, tuple[int, bool, bool]] = {}
        # MiniCPM-o length stops waiting for their final own row. The terminal-row
        # helpers read it directly: update_from_output calls them only when the
        # map exists, and schedule() only past the MiniCPM-o model check.
        self._minicpmo45_terminal_rows: dict[str, _MiniCPMO45TerminalRow] = {}

        # KV-wait start ts for the vllm_omni:kv_wait_s metric; see
        # _emit_kv_wait_output for the engine-core → orchestrator carry.
        self._kv_wait_start_ts: dict[str, float] = {}
        self._init_omni_io_scheduling_state()
        if self.recompute_preemption_fails:
            self._preemption_reserve = install_preemption_reserve(self)
        install_decode_allocate_fast_path(self.kv_cache_manager)
        # Snapshot prompt length for each streaming input update
        self._new_prompt_len_snapshot: dict[str, int] = {}
        # Streaming sessions finished because their next prompt extension
        # would exceed max_model_len: request_id -> (client_index, reason).
        # Drained into an explicit FinishReason.ERROR output on the next
        # update_from_output so the client learns why the session ended.
        self._streaming_context_overflow: dict[str, tuple[int, str]] = {}
        # Keep rejecting in-flight appends after the error output is drained,
        # until the engine consumes the owner's abort from its ordered input queue.
        self._overflowed_streaming_requests: set[str] = set()
        # Replies to updates upstream dropped, frozen at rejection as
        # (session, client_index, output) and drained together with
        # ``dropped_streaming_updates``.
        self._dropped_streaming_update_replies: list[tuple[Request, int, OmniEngineCoreOutput]] = []
        self._hold_payloadless_outputs = _holds_payloadless_outputs(self.vllm_config.model_config)
        self._model_input_streams = {}
        # External finishes release Request before their terminal output is assembled.
        self._held_token_ids: dict[str, list[int]] = {}
        extra = self._get_scheduler_extra_config()
        self._init_prefill_admission_policy(extra)
        self._init_generation_coalescing(extra)
        self._pd_completed_outputs: list[tuple[int, OmniEngineCoreOutput]] = []

    def add_request(self, request: Request) -> None:
        if request.request_id in getattr(self, "_overflowed_streaming_requests", ()):
            logger.debug("[Omni] Dropping append for overflowed request %s pending ordered abort", request.request_id)
            return
        if self._window_policy is not None and request.request_id not in self.requests:
            if retired := self._window_policy.superseded_by(request, self.requests):
                self.finish_requests(retired, RequestStatus.FINISHED_ABORTED)
            max_prompt_len = self.max_model_len - self._streaming_sample_room()
            required = self._window_policy.prepare_admission(request, max_prompt_len)
            if required is not None:
                self._record_context_overflow(request, required, self.max_model_len)
                return
        params = request.sampling_params
        is_pd_resume = getattr(request, "pd_continuation", None) is not None
        is_pd_prefill = params is not None and not is_pd_resume and is_pd_prefill_params(params)
        # Y3: a PD continuation already has its prompt KV delivered
        # by the worker-layer pipeline (pd_kv_y3), so the scheduler must treat
        # the whole prompt as computed and skip re-prefill.
        if is_pd_resume:
            request.num_computed_tokens = request.pd_continuation.prompt_len
            # The producer already appended y1 to output_token_ids.  If y1 is
            # by itself terminal (max_tokens=1, EOS, stop token or stop string),
            # D must not emit a second token.  Keep the flag for the first
            # forward, which is still needed to pull P's prompt KV into D's
            # physical block table.
            _status_before, _reason_before = request.status, request.stop_reason
            _y1_stopped = check_stop(request, self.max_model_len)
            request.status, request.stop_reason = _status_before, _reason_before
            request._pd_terminal_y1 = bool(_y1_stopped or request.pd_continuation.stop_string is not None)
            # Admission gate: the first scheduled step is receive-only. The
            # worker confirms the prompt blocks in its output before any decode
            # forward is allowed to sample.
            request._pd_kv_pending = True
        if is_pd_resume or is_pd_prefill:
            parallel = self.vllm_config.parallel_config
            # P's one-sample budget is enforced when its output arrives, so
            # it cannot submit another step before that output is processed.
            # D uses the normal AsyncScheduler placeholder accounting; y1 is
            # already confirmed history and must not create a placeholder.
            if is_pd_prefill and self.scheduler_config.async_scheduling:
                raise ValueError("PD first-token producer requires synchronous scheduling")
            if (
                self.vllm_config.speculative_config is not None
                or parallel.pipeline_parallel_size != 1
                or getattr(parallel, "decode_context_parallel_size", 1) != 1
                or getattr(parallel, "prefill_context_parallel_size", 1) != 1
                or request.resumable
            ):
                raise ValueError("PD first-token continuation requires PP/CP=1, no speculation, no resumable input")
        ckpt_coord = getattr(self, "_hybrid_checkpoint_coordinator", None)
        if ckpt_coord is not None and request.request_id in self.requests:
            existing = self.requests[request.request_id]
            req_buf = getattr(request, "model_intermediate_buffer", None)
            from vllm_omni.core.sched.hybrid_checkpoint import ORDERED_CONTROL_BARRIER_KEY

            is_incoming_interruption = isinstance(req_buf, dict) and req_buf.get(ORDERED_CONTROL_BARRIER_KEY) is True
            if is_incoming_interruption:
                existing._queued_interruption_barriers = (
                    int(getattr(existing, "_queued_interruption_barriers", 0) or 0) + 1
                )
                if existing.status == RequestStatus.RUNNING and not getattr(
                    existing, "_is_interruption_barrier", False
                ):
                    # Stop an active mid-generation response promptly on the next
                    # decode token so the queued interruption barrier runs immediately.
                    cur_out = int(getattr(existing, "num_output_tokens", 0) or 0)
                    if existing.max_tokens is None or existing.max_tokens > cur_out + 1:
                        existing.max_tokens = cur_out + 1
            has_pending_interruption = bool(
                getattr(existing, "_is_interruption_barrier", False)
                or int(getattr(existing, "_queued_interruption_barriers", 0) or 0) > 0
            )
            if existing.status == RequestStatus.RUNNING and not has_pending_interruption:
                from vllm_omni.core.sched.hybrid_checkpoint import (
                    DeferredCheckpointRestore,
                    extract_checkpoint_directive,
                )

                for info in (
                    req_buf,
                    getattr(request, "additional_information", None),
                ):
                    save_tag, restore_tag, expected_gen, enc_cursor, pause_park = extract_checkpoint_directive(info)
                    if pause_park:
                        perf_chunk = perf_chunk_from_buffer(getattr(request, "model_intermediate_buffer", None))
                        update_mm_features = getattr(request, "mm_features", None)
                        quiescent_now = ckpt_coord.request_pause_and_park(existing, discard_uncommitted=True)
                        if quiescent_now:
                            if existing in self.running:
                                self.running.remove(existing)
                            self.num_waiting_for_streaming_input += 1
                            if restore_tag is not None:
                                self._apply_hybrid_checkpoint_restore(
                                    existing,
                                    restore_tag=restore_tag,
                                    expected_gen=expected_gen,
                                    save_tag=save_tag,
                                    enc_cursor=enc_cursor,
                                    new_prompt_token_ids=list(request.prompt_token_ids),
                                    new_mm_features=list(update_mm_features) if update_mm_features else None,
                                    arrival_time=request.arrival_time,
                                    sampling_params=request.sampling_params,
                                    perf_chunk=perf_chunk,
                                    enqueue=True,
                                )
                            elif existing not in self.kv_holding_waiting:
                                self.kv_holding_waiting.add_request(existing)
                            return
                        if restore_tag is not None:
                            ckpt_coord.defer_restore(
                                existing.request_id,
                                DeferredCheckpointRestore(
                                    tag=restore_tag,
                                    expected_generation=expected_gen,
                                    save_tag_after=save_tag,
                                    encoder_cursor=enc_cursor,
                                    new_prompt_token_ids=list(request.prompt_token_ids),
                                    new_mm_features=list(update_mm_features) if update_mm_features else None,
                                    arrival_time=request.arrival_time,
                                    sampling_params=request.sampling_params,
                                    perf_chunk=perf_chunk,
                                ),
                            )
                        return
        is_initial = request.request_id not in self.requests
        super().add_request(request)
        # A streaming update may still be queued behind the current prefill.
        # Only _update_request_as_session may arm the save for that update.
        if ckpt_coord is not None and is_initial and self.requests.get(request.request_id) is request:
            from vllm_omni.core.sched.hybrid_checkpoint import extract_checkpoint_directive

            for info in (
                getattr(request, "model_intermediate_buffer", None),
                getattr(request, "additional_information", None),
            ):
                save_tag, _, _, enc_cursor, _ = extract_checkpoint_directive(info)
                if save_tag is not None:
                    ckpt_coord.arm_save(request.request_id, tag=save_tag, encoder_cursor=enc_cursor)
                    break

    def register_input_stream(self, request_id: str, stream: object) -> None:
        """Register a stream that was validated before scheduler admission."""
        self._model_input_streams[request_id] = stream

    def append_text(self, update: TextInputUpdate) -> None:
        """Append only to an active, explicitly opted-in request."""
        stream = self._model_input_streams.get(update.request_id)
        request = self.requests.get(update.request_id)
        if stream is None or request is None or request.is_finished():
            raise ValueError(f"No active input stream for request {update.request_id}")
        stream.append(update.token_ids, final=update.final)

    def _fail_input_stream_request(self, request: Request, reason: str) -> None:
        pending = getattr(self, "_pending_input_timeout_outputs", None)
        if pending is None:
            pending = self._pending_input_timeout_outputs = {}
        request.stop_reason = reason
        pending[request.request_id] = (
            request.client_index,
            OmniEngineCoreOutput(
                request_id=request.request_id, new_token_ids=[], finish_reason=FinishReason.ERROR, stop_reason=reason
            ),
        )
        self.finish_requests(request.request_id, RequestStatus.FINISHED_ERROR)

    def release_overflowed_requests(self, request_ids: Iterable[str]) -> None:
        """Release admission fences after an ordered abort, never an eager one."""
        overflowed = getattr(self, "_overflowed_streaming_requests", None)
        if overflowed is not None:
            overflowed.difference_update(request_ids)

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        status_before_update = request.status
        has_output_placeholders = request.num_output_placeholders > 0
        token_ids, stopped = super()._update_request_with_output(request, new_token_ids, is_stale=is_stale)
        continuation = getattr(request, "pd_continuation", None)
        if (
            continuation is not None
            and getattr(request, "_pd_terminal_y1", False)
            and not getattr(request, "_pd_terminal_y1_trimmed", False)
            and token_ids
            and not is_stale
        ):
            # The extra forward was only to receive P's prompt KV.  Drop the
            # sampled successor token and finish on the already-terminal y1;
            # the output processor prepends y1 to the emitted delta.
            for _ in range(len(token_ids)):
                request._output_token_ids.pop()
                request._all_token_ids.pop()
            request.update_block_hashes()
            request._pd_terminal_y1_trimmed = True
            check_stop(request, self.max_model_len)
            if continuation.stop_string is not None:
                request.status = RequestStatus.FINISHED_STOPPED
                request.stop_reason = continuation.stop_string
            return [], True
        params = request.sampling_params
        if (
            params is not None
            and getattr(request, "pd_continuation", None) is None
            and is_pd_prefill_params(params)
            and token_ids
        ):
            # This is an execution boundary, not the user's logical stop rule.
            # Keep the actual first-token sampler masks, but satisfy Mooncake's
            # length-finished contract so it retains the prompt blocks for D.
            if request.num_output_tokens != 1:
                raise RuntimeError("PD producer must execute exactly one sample")
            request.status = RequestStatus.FINISHED_LENGTH_CAPPED
            request.stop_reason = None
            return token_ids, True
        # vLLM 0.33 moved this publication into update_from_output, which
        # Omni overrides. Keep both the plain-decode and general paths on
        # the upstream frontier: materialized KV only, never in-flight KV.
        if (
            not is_stale
            and status_before_update == RequestStatus.RUNNING
            and (has_output_placeholders or self.num_spec_tokens > 0)
        ):
            self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens - request.num_in_flight_tokens)
        return token_ids, stopped

    def _finish_pd_terminal_receives(self) -> None:
        """Complete a terminal y1 after its prompt KV arrives, without forward.

        The regular _free_request path retains blocks for downstream extraction.
        Its result is emitted in update_from_output, after the transfer-only
        worker execution, rather than being mistaken for an abort.
        """
        if not any(getattr(req, "pd_continuation", None) is not None for req in self.requests.values()):
            return
        _skipped_waiting = getattr(self, "skipped_waiting", None)
        queues = (self.waiting,) if _skipped_waiting is None else (self.waiting, _skipped_waiting)
        seen = set()
        for queue in queues:
            for request in list(queue):
                req_id = request.request_id
                continuation = getattr(request, "pd_continuation", None)
                if (
                    continuation is None
                    or req_id in seen
                    or request.status != RequestStatus.WAITING_FOR_REMOTE_KVS
                    or req_id not in self.finished_recving_kv_req_ids
                ):
                    continue
                seen.add(req_id)
                old_status, old_reason = request.status, request.stop_reason
                stopped = check_stop(request, self.max_model_len)
                if continuation.stop_string is not None:
                    request.status = RequestStatus.FINISHED_STOPPED
                    request.stop_reason = continuation.stop_string
                    stopped = True
                terminal_status, terminal_reason = request.status, request.stop_reason
                request.status, request.stop_reason = old_status, old_reason
                if not stopped:
                    continue
                self._update_waiting_for_remote_kv(request)
                if request.num_computed_tokens != continuation.prompt_len:
                    raise RuntimeError("PD terminal continuation requires all prompt KV to be received")
                for pending in queues:
                    pending.remove_requests([request])
                request.status, request.stop_reason = terminal_status, terminal_reason
                finish_reason = request.get_finished_reason()
                prefill_stats = request.take_prefill_stats()
                if prefill_stats is not None:
                    prefill_stats.finalize(self.kv_cache_manager.estimate_cached_tokens(request))
                kv_params, ec_params = self._free_request(request)
                request.pd_output_prefix_pending = False
                self._pd_completed_outputs.append(
                    (
                        request.client_index,
                        OmniEngineCoreOutput(
                            request_id=req_id,
                            new_token_ids=list(continuation.token_ids),
                            # STOP would drop the entire last token in detokenization,
                            # including text before a stop string within y1. Flush y1
                            # normally; the output processor then applies the text stop
                            # and replaces LENGTH with STOP, just as in ordinary AR.
                            finish_reason=FinishReason.LENGTH
                            if continuation.stop_string is not None
                            else finish_reason,
                            stop_reason=None if continuation.stop_string is not None else terminal_reason,
                            kv_transfer_params=kv_params,
                            ec_transfer_params=ec_params,
                            events=request.take_events(),
                            prefill_stats=prefill_stats,
                            trace_headers=request.trace_headers,
                            is_segment_finished=True,
                        ),
                    )
                )

    def _update_waiting_for_remote_kv(self, request: Request):
        continuation = getattr(request, "pd_continuation", None)
        if continuation is not None and request.request_id in self.failed_recving_kv_req_ids:
            raise RuntimeError("PD continuation prompt KV load failed; cannot resume with incomplete KV")
        # [P0 fix] Gate is enforced at the worker layer, not here:
        # npu_ar_model_runner writes the received prompt KV into kv_caches
        # (per-request once, D-side block table only) on the first decode
        # forward, retrying until success, so a continuation request must NOT
        # block here on the AscendStore recv signal. We still hard-fail on
        # producer-side send failures (failed_recving_kv_req_ids above).
        if continuation is not None:
            self.finished_recving_kv_req_ids.add(request.request_id)
        result = super()._update_waiting_for_remote_kv(request)
        if continuation is not None and request.num_computed_tokens != continuation.prompt_len:
            raise RuntimeError("PD continuation expected complete prompt KV, without tail recomputation")
        return result

    def _get_confirmed_num_computed_tokens(self, request: Request) -> int:
        """num_computed_tokens minus async placeholders (KV actually on GPU)."""
        # Output placeholders are zero when async scheduling isn't used
        return request.num_computed_tokens - request.num_output_placeholders

    def _uses_native_mooncake_connector(self) -> bool:
        kv_config = getattr(self.vllm_config, "kv_transfer_config", None)
        return getattr(kv_config, "kv_connector", None) == "MooncakeConnector"

    def _free_request_blocks(self, request: Request) -> None:
        """Keep native Mooncake pages coalescible without changing vLLM APIs."""
        ckpt_coord = getattr(self, "_hybrid_checkpoint_coordinator", None)
        if ckpt_coord is not None:
            ckpt_coord.on_request_preempted_or_finished(request)

        if not self._uses_native_mooncake_connector() or self.kv_cache_manager.enable_caching:
            super()._free_request_blocks(request)
            return
        if not self.defer_block_free or request.last_sched_seq <= self.processed_step_seq:
            free_kv_blocks_in_physical_order(self.kv_cache_manager, request)
            return
        blocks = self.kv_cache_manager.pop_blocks_for_free(request)
        if blocks:
            # vLLM's deferred-free drain reverses this list before returning
            # it to BlockPool, so store the inverse of the desired order.
            blocks.sort(key=lambda block: block.block_id, reverse=True)
            self.deferred_frees.append((self.sched_step_seq, blocks))

    def _resolve_kv_connector_type(self) -> str:
        """Connector backend name for the ``kv_wait_s`` label, or ``unknown``."""
        connector_cfg = self._get_omni_kv_config_value("connector_config")
        if isinstance(connector_cfg, dict):
            c_type = connector_cfg.get("type")
            if isinstance(c_type, str) and c_type:
                return c_type
        return "unknown"

    def _emit_kv_wait_output(
        self,
        outputs: dict[int, list[OmniEngineCoreOutput]],
        req_id: str,
        req: Request,
    ) -> None:
        """Carry the KV-wait duration for ``req_id`` across the process boundary.

        Pops the start ts recorded at ENTER (``_free_request``); skips silently
        when none was recorded. The wait rides ``kv_transfer_params`` to the
        orchestrator, which calls ``observe_kv_wait``.
        """
        start_ts = self._kv_wait_start_ts.pop(req_id, None)
        if start_ts is None:
            return
        kv_wait_s = max(time.monotonic() - start_ts, 0.0)
        outputs.setdefault(req.client_index, []).append(
            OmniEngineCoreOutput(
                request_id=req_id,
                new_token_ids=[],
                kv_transfer_params={
                    "kv_wait_s": kv_wait_s,
                    "connector_type": self._resolve_kv_connector_type(),
                },
            )
        )

    def _clear_kv_wait_starts(self, request_ids: Iterable[str]) -> None:
        """Drop incomplete KV-wait measurements for terminal requests."""
        wait_starts = getattr(self, "_kv_wait_start_ts", None)
        if wait_starts is None:
            return
        for request_id in request_ids:
            wait_starts.pop(request_id, None)

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        """Finish requests and discard any incomplete KV-wait timing."""
        # Annotated explicitly so every branch keeps the same static type
        # (typing-only; the runtime values are unchanged).
        cleanup_ids: tuple[str, ...]
        finish_request_ids: str | Iterable[str] | None
        if isinstance(request_ids, str):
            cleanup_ids = (request_ids,)
            finish_request_ids = request_ids
        elif request_ids is None:
            cleanup_ids = ()
            finish_request_ids = None
        else:
            ids = list(request_ids) if isinstance(request_ids, Iterator) else request_ids
            finish_request_ids = ids
            cleanup_ids = tuple(ids)

        if self._window_policy is not None:
            self._window_policy.before_finish(
                self.requests, cleanup_ids, aborted=finished_status == RequestStatus.FINISHED_ABORTED
            )
        finished = super().finish_requests(finish_request_ids, finished_status)
        self._clear_kv_wait_starts(cleanup_ids)
        return finished

    def _get_kv_transfer_criteria(self) -> dict | None:
        return self._get_omni_kv_config_value("kv_transfer_criteria")

    def _get_omni_kv_config_value(self, key: str, default: Any = None) -> Any:
        config = getattr(self, "_omni_kv_config", None)
        if config is None and hasattr(self, "vllm_config"):
            config = getattr(self.vllm_config.model_config, "omni_kv_config", None)
        if isinstance(config, dict):
            return config.get(key, default)
        return getattr(config, key, default) if config is not None else default

    def _omni_final_stage_flags(self, request: Request) -> tuple[bool, bool]:
        """Return ``(is_current_stage_final, force_kv_transfer)`` from request metadata."""
        payload = getattr(request, "additional_information", None)
        if payload is None:
            return False, False

        cache = getattr(self, "_omits_kv_transfer_cache", None)
        rid = request.request_id
        payload_id = id(payload)
        if cache is not None:
            cached = cache.get(rid)
            if cached is not None and cached[0] == payload_id:
                return cached[1], cached[2]

        info = deserialize_additional_information(payload)
        current_stage_id = getattr(self.vllm_config.model_config, "stage_id", 0)
        if not isinstance(current_stage_id, int):
            # Mock/partial configs may not carry a real stage id; stage 0 is
            # the conservative default used for standalone AR deployments.
            current_stage_id = 0
        is_final = not request_needs_downstream_stage(info.get("omni_final_stage_id"), current_stage_id)
        force_kv = bool(info.get("omni_force_kv_transfer", False))
        if cache is not None:
            cache[rid] = (payload_id, is_final, force_kv)
        return is_final, force_kv

    def _init_dtps_scheduler(self) -> None:
        if not hasattr(self, "vllm_config"):
            return
        _dtps_config = getattr(self.vllm_config.model_config, "dit_load_aware_config", None)
        if not _dtps_config:
            return
        stage_id = getattr(self.vllm_config.model_config, "stage_id", 0)
        threshold = _dtps_config.get("threshold", _DEFAULT_DIT_LOAD_THRESHOLD)
        try:
            self._dtps = DTPSScheduler(
                stage_id=stage_id,
                dit_load_threshold=threshold,
            )
            logger.info(
                "[OmniDTPS] AR stage %s: aging_threshold=%.1fs, dit_load_threshold=%d",
                stage_id,
                self._dtps.aging_s,
                self._dtps.dit_load_threshold,
            )
        except Exception:
            logger.exception(
                "[OmniDTPS] Failed to construct DTPSScheduler; falling back to FCFS on AR stage %s",
                stage_id,
            )
            self._dtps = None

    def update_dit_load(self, dit_load: DitLoadSnapshot) -> None:
        """Receive DiT load snapshot from the Orchestrator."""
        if self._dtps is not None:
            logger.info(
                "[OmniDTPS] AR scheduler received dit_load: waiting=%s running=%s fresh=%s",
                dit_load.get("total_waiting") if isinstance(dit_load, dict) else None,
                dit_load.get("total_running") if isinstance(dit_load, dict) else None,
                dit_load.get("fresh") if isinstance(dit_load, dict) else None,
            )
            self._dtps.update_dit_load(dit_load)

    def _request_omits_kv_transfer_to_next_stage(self, request: Request) -> bool:
        """True when this final-stage request does not need downstream KV."""
        is_final, force_kv = self._omni_final_stage_flags(request)
        return is_final and not force_kv

    def _request_omits_chunk_transfer_to_next_stage(self, request: Request) -> bool:
        """True when this request has no downstream chunk consumer.

        CFG companions still force KV transfer but are stage-0-final for
        ordinary inter-stage chunks, so they omit ``save_async`` here.
        """
        is_final, _ = self._omni_final_stage_flags(request)
        return is_final

    def _init_prefill_admission_policy(self, extra: Mapping[str, Any]) -> None:
        """Initialize optional prefill admission."""
        self._prefill_admission_min_batch = int(extra.get("ar_prefill_admission_min_batch", 0) or 0)
        self._prefill_admission_max_wait_s = float(extra.get("ar_prefill_admission_max_wait_ms", 0) or 0) / 1000
        self._prefill_admission_min_running = int(extra.get("ar_prefill_admission_min_running", 0) or 0)
        if self._prefill_admission_min_batch > 1 and self._prefill_admission_max_wait_s <= 0:
            raise ValueError("ar_prefill_admission_min_batch > 1 needs ar_prefill_admission_max_wait_ms > 0")
        if self._prefill_admission_min_running < 0:
            raise ValueError("ar_prefill_admission_min_running must be >= 0")
        self._prefill_admission_high_load: tuple[int, int, float] | None = None
        high = extra.get("ar_prefill_admission_high_load")
        if high is not None:
            if not isinstance(high, Mapping) or self._prefill_admission_min_batch <= 1:
                raise ValueError("ar_prefill_admission_high_load requires a mapping and enabled prefill admission")
            running = int(high.get("min_running", 0))
            batch = int(high.get("min_batch", 0))
            wait_s = float(high.get("max_wait_ms", 0)) / 1000
            if running <= self._prefill_admission_min_running or batch <= 1 or not 0 < wait_s < math.inf:
                raise ValueError("Invalid ar_prefill_admission_high_load min_running, min_batch or max_wait_ms")
            self._prefill_admission_high_load = running, batch, wait_s
        if self._prefill_admission_min_batch > 1:
            logger.info(
                "Prefill admission batching: %d requests or %.0f ms while >= %d run",
                self._prefill_admission_min_batch,
                self._prefill_admission_max_wait_s * 1000,
                self._prefill_admission_min_running,
            )

    def _generation_coalescing_incompatibility(self, extra: Mapping[str, Any]) -> str | None:
        if self._prefill_admission_min_batch > 1:
            return "generation coalescing and ar_prefill_admission_* cannot be enabled together"
        if self._talker_refill_coalesce:
            return (
                "generation coalescing and coalesce_kstep_refill cannot be enabled together; "
                "disable one of these policies"
            )
        parallel = self.vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            return "AR generation batch waiting requires TP1/PP1"
        if extra.get("generation_coalescing_policy", "fixed") != "fixed":
            return "AR generation batch waiting supports only the fixed coalescing policy"
        return None

    def _init_generation_coalescing(self, extra: Mapping[str, Any]) -> None:
        """Initialize AR execution batching after admission policy setup."""
        self._last_talker_refill_deferred = False
        refill = extra.get("coalesce_kstep_refill", extra.get("minicpmo_talker_refill_coalesce"))
        self._talker_refill_coalesce = refill is True
        if "generation_min_batch_size" not in extra and "ar_default_generation_min_batch_size" in extra:
            target = int(extra["ar_default_generation_min_batch_size"])
            if target > self.max_num_running_reqs or self._generation_coalescing_incompatibility(extra):
                target = 1
            extra = {**extra, "generation_min_batch_size": target}
        super()._init_generation_coalescing(extra)
        if self._generation_min_batch_size > 1 and self._generation_max_wait_s:
            reason = self._generation_coalescing_incompatibility(extra)
            if reason:
                raise ValueError(reason)
            if self._get_coalescing_ready_request_ids() is None:
                logger.warning("AR generation batch waiting ignored: requires input readiness support")
                self._generation_max_wait_s = 0.0

    def _get_ar_coalescing_ready_request_ids(self) -> set[str]:
        """Count candidates, leaving allocation and execution limits upstream."""
        input_ready = self._get_coalescing_ready_request_ids()
        if input_ready is None:
            return set()
        ready: set[str] = set()
        for queue in (self.running, self.waiting, self.kv_holding_waiting):
            for request in queue:
                if request.request_id not in self.requests:
                    continue
                if request.status == RequestStatus.RUNNING:
                    has_token_work = queue is self.running and (
                        request.num_tokens_with_spec + request.num_output_placeholders > request.num_computed_tokens
                    )
                elif request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                    has_token_work = queue is not self.running
                else:
                    continue
                if request.request_id in input_ready or has_token_work:
                    ready.add(request.request_id)
        return ready

    def _should_defer_ar_generation(self, ready_ids: set[str]) -> bool:
        """Bound batch waiting without restarting the deadline as inputs arrive."""
        max_wait = getattr(self, "_generation_max_wait_s", 0.0)
        target = getattr(self, "_generation_min_batch_size", 1)
        if not max_wait or target <= 1 or self._pause_state != PauseState.UNPAUSED:
            self._generation_batch_deadline = None
            return False
        if not ready_ids or self._generation_batch_ready(ready_ids):
            self._generation_batch_deadline = None
            return False
        now = time.monotonic()
        if self._generation_batch_deadline is None:
            self._generation_batch_deadline = now + max_wait
        if now >= self._generation_batch_deadline:
            self._generation_batch_deadline = None
            return False
        return True

    def _should_defer_waiting_admission(self) -> bool:
        min_batch = getattr(self, "_prefill_admission_min_batch", 0)
        if (
            min_batch <= 1
            or not self.running
            or not self.waiting
            or len(self.running) < self._prefill_admission_min_running
        ):
            return False
        max_wait_s = self._prefill_admission_max_wait_s
        high = getattr(self, "_prefill_admission_high_load", None)
        if high is not None and len(self.running) >= high[0]:
            _, min_batch, max_wait_s = high
        if len(self.waiting) >= min_batch:
            return False
        oldest = min(request.arrival_time for request in self.waiting)
        return time.time() - oldest < max_wait_s

    def _should_coalesce_talker_refill(self) -> bool:
        """Give a near-full K-step batch one decode step to free more slots."""
        if (
            not getattr(self, "_talker_refill_coalesce", False)
            or self._last_talker_refill_deferred
            or not self._talker_kstep_armed()
            or not self.waiting
            or self.kv_holding_waiting
            or self.num_waiting_for_streaming_input
            or len(self.running) < 8
            or not 1 <= self.max_num_running_reqs - len(self.running) <= 2
        ):
            return False
        if any(request.resumable or request.num_computed_tokens for request in self.waiting):
            return False
        oldest = min(request.arrival_time for request in self.waiting)
        return time.time() - oldest < 0.650 and all(
            not request.resumable
            and request.num_in_flight_tokens == 0
            and request.num_computed_tokens >= len(request.prompt_token_ids)
            and len(request.spec_token_ids) == self.num_spec_tokens
            for request in self.running
        )

    def _process_kv_transfer_trigger(self, request: Request, new_token_ids: list[int]) -> bool:
        """
        Check triggers and process side effects (marking transfer).
        Returns True if request should be STOPPED.
        Returns False if request should continue (even if transfer was triggered).
        """
        if not self.kv_transfer_criteria:
            return False

        # Do not prefill-stop for downstream KV when this request ends here.
        if self._request_omits_kv_transfer_to_next_stage(request):
            return False

        if request.request_id in self.waiting_for_transfer_free:
            return False

        criteria_type = self.kv_transfer_criteria.get("type")
        stop_decode_on_trigger = self.kv_transfer_criteria.get("stop_after_transfer", True)

        if request.request_id in self.transfer_triggered_requests:
            # Deferred stop: once KV extraction is complete (no longer in
            # active_kv_transfers), stop the request.  This guarantees the
            # kv_ready signal was emitted while the request was still alive.
            if (
                request.request_id in self.pending_stop_after_extraction
                and request.request_id not in self.active_kv_transfers
            ):
                self.pending_stop_after_extraction.discard(request.request_id)
                request.status = RequestStatus.FINISHED_STOPPED
                return True
            return False

        # seq_len for KV transfer must exclude async placeholders.
        confirmed_computed = self._get_confirmed_num_computed_tokens(request)

        if criteria_type == "prefill_finished":
            if confirmed_computed >= request.num_prompt_tokens:
                self._commit_kv_transfer_trigger(
                    request.request_id,
                    confirmed_computed,
                    stop_decode_on_trigger,
                )
                return False

        elif criteria_type == "special_token":
            target_token_id = self.kv_transfer_criteria.get("token_id")
            if target_token_id is not None and target_token_id in new_token_ids:
                idx = new_token_ids.index(target_token_id)
                tokens_to_exclude = len(new_token_ids) - (idx + 1)
                snapshot_len = confirmed_computed - tokens_to_exclude
                self._commit_kv_transfer_trigger(
                    request.request_id,
                    snapshot_len,
                    stop_decode_on_trigger,
                )
                return False

        return False

    def _commit_kv_transfer_trigger(
        self,
        req_id: str,
        seq_len: int,
        stop_after_transfer: bool,
    ) -> None:
        self.transfer_triggered_requests.add(req_id)
        self._mark_request_for_kv_transfer(req_id, seq_len)
        if stop_after_transfer and req_id in self.requests_needing_kv_transfer:
            self.pending_stop_after_extraction.add(req_id)

    @staticmethod
    def _uses_native_duplex_sampler(request: Request) -> bool:
        if request.resumable:
            return True
        payload = getattr(request, "additional_information", None)
        if isinstance(payload, AdditionalInformationPayload):
            entry = payload.entries.get("duplex")
            duplex = entry.scalar_data if entry is not None else None
        else:
            duplex = payload.get("duplex") if payload else None
        return isinstance(duplex, dict) and duplex.get("data_plane") is True

    def _propose_scheduler_ngram(self, req_id: str) -> list[int]:
        request = self.requests.get(req_id)
        if (
            request is None
            or request.is_finished()
            or request.is_prefill_chunk
            or self._uses_native_duplex_sampler(request)
            or request.sampling_params is None
            or request.sampling_params.sampling_type != SamplingType.GREEDY
            or not request.output_token_ids
        ):
            return []
        proposer = self._scheduler_ngram
        assert proposer is not None
        return proposer(
            np.asarray(request.all_token_ids, dtype=np.int32),
            self._ngram_min,
            self._ngram_max,
            self.max_model_len,
            self.num_spec_tokens,
        ).tolist()

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        """Normalize draft buffers before scheduling.

        A buffer must be empty or contain exactly num_spec_tokens drafts.
        Clear inconsistent buffers together so the next decode has uniform spans."""
        config = getattr(self, "vllm_config", None)
        speculative = getattr(config, "speculative_config", None)
        model = getattr(config, "model_config", None)
        if (
            getattr(model, "model_stage", None) == "llm"
            and any("MiniCPMO45" in arch for arch in (getattr(model, "architectures", None) or ()))
            and getattr(model, "session_mode", None) == "duplex"
            and speculative is not None
            and speculative.method == "dspark"
        ):
            filtered = []
            for request_id, tokens in zip(draft_token_ids.req_ids, draft_token_ids.draft_token_ids):
                request = self.requests.get(request_id)
                payload = getattr(request, "additional_information", None)
                info = deserialize_additional_information(payload) if payload is not None else {}
                duplex = info.get("duplex")
                native_duplex = info.get("native_duplex") or (
                    isinstance(duplex, dict) and duplex.get("data_plane") is True
                )
                filtered.append([] if native_duplex else tokens)
            draft_token_ids = DraftTokenIds(draft_token_ids.req_ids, filtered)
        if getattr(self, "_scheduler_ngram", None) is not None:
            draft_token_ids = DraftTokenIds(
                draft_token_ids.req_ids,
                [self._propose_scheduler_ngram(req_id) for req_id in draft_token_ids.req_ids],
            )
        for req_id, drafts in zip(draft_token_ids.req_ids, draft_token_ids.draft_token_ids):
            request = self.requests.get(req_id)
            if (
                drafts
                and request is not None
                and request.resumable
                and (
                    request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
                    or request.num_computed_tokens < request.num_prompt_tokens
                )
            ):
                # post_step can return drafts after update_from_output already
                # ended this segment and installed the next prompt. Never
                # let those drafts become lookahead for the new segment.
                drafts.clear()
        super().update_draft_token_ids(draft_token_ids)
        if not self._talker_kstep_armed():
            return
        num_spec = int(getattr(self, "num_spec_tokens", 0) or 0)
        if num_spec <= 0:
            return
        running = getattr(self, "running", None)
        if not running:
            return
        lens = sorted({len(getattr(req, "spec_token_ids", ()) or ()) for req in running})
        # A 0 in the set is a prefill chunk's buffer (legitimately empty),
        # but a {0, num_spec} *mix* is itself uneven: the next schedule()
        # books a width-1 row for the empty buffer next to a 1+num_spec row
        # for the full one, so any multi-value set goes.
        if lens == [num_spec]:
            return
        # Mixed widths would force the next step onto a single-frame span,
        # wasting stage 1's K-position reservation and halving wide-batch
        # throughput. Fill the short buffers to ``num_spec`` so consecutive
        # steps all run the multi-frame loop. The uniform all-empty set is
        # filled for the same reason: the step after a bare proposer pass has
        # no drafts at all, and leaving it at width 1 would keep the K-step
        # disarmed until something else re-arms it (measured wide-batch
        # collapse: 16-row batches ran single-frame for entire runs).
        filled = 0
        max_model_len = getattr(self, "max_model_len", None)
        for req in running:
            have = len(getattr(req, "spec_token_ids", ()) or ())
            if have >= num_spec:
                continue
            # Never book spec slots past the context limit: upstream's
            # pad_spec_decode applies the same check before widening a row.
            if max_model_len is not None:
                num_tokens = len(getattr(req, "all_token_ids", ()) or ())
                if num_tokens + num_spec > max_model_len:
                    continue
            req.spec_token_ids = [CONTINUE_TOKEN_ID] * num_spec
            filled += 1
        if filled:
            logger.debug(
                "[kstep] padded %d short draft buffers %s to num_spec=%d across %d running requests",
                filled,
                lens,
                num_spec,
                len(running),
            )

    def _talker_waiting_prefill_may_run(self) -> bool:
        """Check whether waiting input can join this step.

        Retain K-step drafts when running and streaming-input slots already
        fill capacity. A waiting request then cannot introduce a prefill."""
        if not self.waiting:
            return False
        max_running = getattr(self, "max_num_running_reqs", None)
        if max_running is None:
            # Unknown capacity: assume the waiting request joins (the
            # pre-existing behaviour, which is the safe direction -- an
            # uneven batch is dropped a step later instead of being fed to
            # the runner as a mixed span).
            return True
        num_running = len(self.running) + int(getattr(self, "num_waiting_for_streaming_input", 0) or 0)
        return num_running < int(max_running)

    def _drop_talker_drafts_if_prefill_pending(self, *, prefill_admission_deferred: bool = False) -> None:
        """Clear batch drafts when the next step would have uneven query spans.

        Prefill, streaming input and requests near the context limit may
        require different widths. Schedule one frame per decode request
        until uniform K-step spans can resume."""
        if not self._talker_kstep_armed():
            return
        num_spec = int(getattr(self, "num_spec_tokens", 0) or 0)
        max_len = getattr(self, "max_model_len", None)
        try:
            max_len = int(max_len) if max_len is not None else None
        except (TypeError, ValueError):
            max_len = None
        prefill_pending = not prefill_admission_deferred and self._talker_waiting_prefill_may_run()
        widths: set[int] = set()
        starved_req_ids: list[str] = []
        for req in self.running:
            computed = int(req.num_computed_tokens)
            prompt_len = len(req.prompt_token_ids)
            total = int(getattr(req, "num_tokens", prompt_len))
            delta = total - computed
            if computed < prompt_len:
                prefill_pending = True
                continue
            if delta <= 0:
                # Nothing scheduled for this request; it owns no rows.
                continue
            if delta == 1:
                can_pad = max_len is None or computed + 1 + num_spec + 1 <= max_len
                if num_spec > 0:
                    if can_pad:
                        widths.add(1 + num_spec)
                    else:
                        widths.add(1)
                        starved_req_ids.append(req.request_id)
            else:
                widths.add(delta)
        uneven = len(widths) > 1
        if not prefill_pending and not uneven:
            return
        # A request too close to max_model_len to carry the padded width
        # schedules a single row next to the neighbours' 1+num_spec. Do NOT
        # finish it here: finishing bypasses the final output, so the
        # downstream stage never sees a terminal chunk and its input-stall
        # watchdog fails the request after 600s (seed-tts WER regression:
        # 8/20 requests). Instead let it ride along -- dropping every draft
        # books a uniform single-frame step, the engine's own
        # FINISHED_LENGTH_CAPPED caps the request within num_spec+2 steps
        # through the normal output path, and constant_drafts re-arms the
        # K-step right after.
        if not prefill_pending and starved_req_ids:
            # Every one of these steps forfeits the batch's drafts, which
            # visibly eats into the K-step RTF gain when several requests
            # reach the context edge at different times. Log once per
            # request so the drain is observable without flooding the log.
            logged = getattr(self, "_kstep_starved_logged", None)
            if logged is None:
                logged = set()
                self._kstep_starved_logged = logged
            fresh = [rid for rid in starved_req_ids if rid not in logged]
            if fresh:
                logged.update(fresh)
                logger.warning(
                    "[kstep] %d request(s) starved of the padded width "
                    "(near max_model_len); the batch drops its drafts "
                    "until FINISHED_LENGTH_CAPPED closes them: %s",
                    len(fresh),
                    ", ".join(map(str, fresh)),
                )
        for req in self.running:
            if req.spec_token_ids:
                req.spec_token_ids = []

    def _limit_thinker_drafts(self, scheduler_output: SchedulerOutput) -> None:
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        if not spec_tokens:
            return

        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        draft_limit = scheduler_output.num_spec_tokens_to_schedule
        scheduler_ngram = self._scheduler_ngram is not None
        for req_id in num_scheduled_tokens:
            request = self.requests[req_id]
            params = request.sampling_params
            # Native duplex needs one logit row per request. On the MRv2
            # scheduler Ngram path, also keep non-greedy requests on the
            # ordinary sampler when they share a step with greedy requests.
            if self._uses_native_duplex_sampler(request) or (
                scheduler_ngram and params is not None and params.sampling_type != SamplingType.GREEDY
            ):
                draft_limit = 0
                break
        else:
            if not scheduler_ngram:
                return
        for req_id, drafts in list(spec_tokens.items()):
            keep = min(len(drafts), draft_limit)
            if scheduler_ngram and -1 in drafts:
                # A full prefix hit can book placeholder drafts on admission.
                # Scheduler-owned Ngram has no tokens to fill those slots.
                keep = min(keep, drafts.index(-1))
            num_dropped = len(drafts) - keep
            if num_dropped <= 0:
                continue
            num_scheduled_tokens[req_id] -= num_dropped
            scheduler_output.total_num_scheduled_tokens -= num_dropped
            if keep:
                spec_tokens[req_id] = drafts[:keep]
            else:
                del spec_tokens[req_id]

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        """Normalize K-step spans before upstream books token counters.

        The booked and executed widths must match for both computed tokens
        and in-flight tokens. Rewriting after booking leaks in-flight tokens."""
        if getattr(self, "_thinker_ngram", False):
            self._limit_thinker_drafts(scheduler_output)
        self._enforce_kstep_span_uniformity(scheduler_output)
        self._trim_minicpmo45_terminal_drafts(scheduler_output)
        if self._window_policy is not None:
            self._window_policy.before_book(self.requests, scheduler_output)
        super()._update_after_schedule(scheduler_output)

    def _find_text_input_waits(self) -> set[str]:
        """Expire text waits before isolating queues, then return the blocked IDs."""
        streams = getattr(self, "_model_input_streams", None)
        if not streams:
            return set()
        blocked_ids = set()
        now = time.monotonic()
        for request_id, stream in list(streams.items()):
            request = self.requests[request_id]
            if stream.is_ready(request):
                stream.wait_started_at = None
            elif stream.wait_started_at is None:
                stream.wait_started_at = now
                blocked_ids.add(request_id)
            elif now - stream.wait_started_at >= _TEXT_INPUT_WAIT_TIMEOUT_SECONDS:
                self._fail_input_stream_request(
                    request, f"Timed out waiting for text input after {_TEXT_INPUT_WAIT_TIMEOUT_SECONDS:g}s"
                )
            else:
                blocked_ids.add(request_id)
        return blocked_ids

    def _prepare_text_input_waits(self, blocked_ids: set[str]):
        """Park input-starved requests and return this tick's restoration data."""
        if not blocked_ids:
            return None
        original_running = list(self.running)
        held = {request for request in original_running if request.request_id in blocked_ids}
        held_waiting = []
        for waiting_queue in (self.waiting, self.kv_holding_waiting):
            blocked = [request for request in waiting_queue if request.request_id in blocked_ids]
            if blocked:
                waiting_queue.remove_requests(blocked)
                held_waiting.append((waiting_queue, blocked))
        original_running_limit = self.max_num_running_reqs
        original_active_limit = self.max_num_active_reqs
        if held:
            self.running[:] = [request for request in self.running if request not in held]
            self.max_num_running_reqs -= len(held)
            self.max_num_active_reqs -= len(held)
        return original_running, held, held_waiting, original_running_limit, original_active_limit

    def _restore_text_input_waits(self, waiting_state) -> None:
        """Restore parked requests before the outer Omni queue/limit restoration."""
        if waiting_state is None:
            return
        original_running, held, held_waiting, original_running_limit, original_active_limit = waiting_state
        self.max_num_running_reqs = original_running_limit
        self.max_num_active_reqs = original_active_limit
        if held:
            retained = set(self.running)
            # Restore the order of running requests as well
            self.running[:] = [request for request in original_running if request in held or request in retained] + [
                request for request in self.running if request not in original_running
            ]
        for waiting_queue, blocked in held_waiting:
            waiting_queue.prepend_requests(blocked)

    def _attach_text_input_updates(self, scheduler_output: SchedulerOutput) -> None:
        streams = getattr(self, "_model_input_streams", None)
        if not streams:
            return
        for new_request in scheduler_output.scheduled_new_reqs:
            new_request = cast(OmniNewRequestData, new_request)
            stream = streams.get(new_request.req_id)
            if stream is not None:
                new_request.model_intermediate_buffer = {
                    **(new_request.model_intermediate_buffer or {}),
                    "input_stream_update": stream.take_update(reset=True),
                }
        cached = cast(OmniCachedRequestData, scheduler_output.scheduled_cached_reqs)
        for request_id in cached.req_ids:
            stream = streams.get(request_id)
            update = stream.take_update(reset=False) if stream is not None else None
            if update is not None:
                additional = getattr(cached, "additional_information", None)
                if additional is None:
                    additional = cached.additional_information = {}
                previous = additional.get(request_id)
                additional[request_id] = {
                    **(deserialize_additional_information(previous) if previous else {}),
                    "input_stream_update": update,
                }

    @staticmethod
    def _request_is_runnable(request: Any) -> bool:
        """Whether upstream would consider this request runnable now.

        A resumable session parked in ``WAITING_FOR_STREAMING_REQ`` is skipped by
        upstream until its client sends the next segment, so it must not drive
        the solo decision: an idle seeded session would otherwise hide every
        other queue while the engine has free capacity (review P2 on #9937).
        It is counted again as soon as the update lands and makes it runnable.
        """
        return getattr(request, "status", None) != RequestStatus.WAITING_FOR_STREAMING_REQ

    def _parked_running_requests(self) -> tuple[Any, ...]:
        """Running requests parked in the chunk-transfer layer for this step.

        ``_process_pending_omni_inputs`` runs before the isolation scan and can
        move a running request into the adapter's (or native coordinator's)
        chunk-waiting deques until the step ends. Those rows are still running
        for admission purposes: the engine has no free capacity, and a request
        admitted now would be co-batched once the step restores them (review
        P2 on #9937).
        """
        parked: tuple[Any, ...] = ()
        adapter = getattr(self, "chunk_transfer_adapter", None)
        if adapter is not None:
            parked += (
                *getattr(adapter, "waiting_for_chunk_running_requests", ()),
                *getattr(adapter, "_held_non_active", ()),
            )
        coordinator = getattr(self, "input_coordinator", None)
        if coordinator is not None:
            # Native-coordinator path: same park/restore contract as the adapter.
            parked += tuple(getattr(coordinator, "_waiting_for_chunk_running", ()))
        return parked

    def _seeded_isolation_plan(self) -> tuple[bool, bool]:
        """Whether to defer admission and/or admit only a waiting seeded request."""
        parked_running = self._parked_running_requests()
        return isolation_plan(
            # Adapter/coordinator-parked runners still occupy the engine this
            # step; counting only ``self.running`` would solo-admit a seeded
            # request and then co-batch it on restore (review P2 on #9937).
            has_running=bool(self.running) or bool(parked_running),
            seeded_running=any(
                request_is_seeded(getattr(r, "sampling_params", None)) for r in (*self.running, *parked_running)
            ),
            seeded_waiting=any(
                request_is_seeded(getattr(r, "sampling_params", None)) and self._request_is_runnable(r)
                for r in (*self.waiting, *self.kv_holding_waiting)
            ),
        )

    def _promote_seeded_request(self, queues: tuple[str, ...] = ("kv_holding", "waiting")) -> tuple[str, object] | None:
        """Move the oldest seeded request of the given queues to the front.

        Returns ``(queue_name, request)`` for the promoted request, or ``None``
        when none of the requested queues holds a runnable seeded request.
        """
        for name in queues:
            queue = self.kv_holding_waiting if name == "kv_holding" else self.waiting
            target = next(
                (
                    r
                    for r in queue
                    if request_is_seeded(getattr(r, "sampling_params", None)) and self._request_is_runnable(r)
                ),
                None,
            )
            if target is None:
                continue
            if queue.peek_request() is not target:
                queue.remove_request(target)
                queue.prepend_request(target)
            return name, target
        return None

    def _runnable_kv_holders(self, *, seeded: bool) -> list[object]:
        return [
            request
            for request in self.kv_holding_waiting
            if self._request_is_runnable(request)
            and request_is_seeded(getattr(request, "sampling_params", None)) == seeded
        ]

    def _paired_with_seeded(self, request: object) -> bool:
        """Whether ``request`` is the companion of a seeded CFG request.

        Draining such a companion alone would split the pair: the pairing
        wrapper deregisters it and the conditioned branch runs unguided
        (review on #9937). The registries are the common pairing one
        (``_cfg_req_to_pair`` / ``_cfg_pairs``) and the CFG scheduler's own
        (``_request_pairs`` / ``_pairs``).
        """
        request_id = getattr(request, "request_id", None)
        for request_registry, pair_registry in (
            ("_cfg_req_to_pair", "_cfg_pairs"),
            ("_request_pairs", "_pairs"),
        ):
            pair_id = getattr(self, request_registry, {}).get(request_id)
            if pair_id is None:
                continue
            roles = getattr(self, pair_registry, {}).get(pair_id) or {}
            members = [self.requests.get(rid) for rid in roles.values()]
            if any(
                member is not None and request_is_seeded(getattr(member, "sampling_params", None)) for member in members
            ):
                return True
        return False

    def _isolation_unit(self, request: object) -> list[object] | None:
        """Requests that must be admitted together with the isolated request.

        ``None`` means the request cannot be isolated safely this step (e.g. an
        incomplete CFG pair); the caller then defers admission instead.
        """
        request_id = getattr(request, "request_id", None)
        pair_id = getattr(self, "_cfg_req_to_pair", {}).get(request_id)
        if pair_id is None:
            return [request]
        # Audex and the other common pairing pipelines register their CFG pair
        # on the ordinary AR scheduler; restricting admission to the
        # conditioned branch would make the pairing wrapper drop the pair and
        # release it unguided (review P1 on #9937).
        roles = getattr(self, "_cfg_pairs", {}).get(pair_id) or {}
        if len(roles) != 2:
            return None
        members = [self.requests.get(roles[role]) for role in ("cond", "uncond")]
        return members if all(member is not None for member in members) else None

    def _isolation_group_size(self, request: object) -> int | None:
        unit = self._isolation_unit(request)
        return None if unit is None else len(unit)

    def _begin_seeded_isolation(
        self,
        *,
        coalesce_talker_refill: bool = False,
        prefill_admission_deferred: bool | None = None,
    ) -> _SeededIsolationStep:
        """Apply this step's seeded-isolation queue surgery.

        Kept out of ``schedule()`` so the policy keeps a small, self-contained
        surface that is easy to rebase (review on #9937).
        """
        seeded_defer, seeded_solo = self._seeded_isolation_plan()
        solo_queue = None
        solo_group = 1
        drain_kv = False
        unit_origins: list[tuple[Request, str]] = []
        if seeded_solo:
            # Upstream drains KV-holding requests first: their blocks are already
            # allocated, so they can finish and release memory for the requests
            # that still need a prefill allocation. A fresh seeded request must
            # not hide that queue. If only unseeded holders are waiting, drain
            # them this step (normal limit, ``waiting`` hidden) instead of
            # solo-admitting a fresh request that may not be able to allocate -
            # that would repeat the same failing plan and livelock (#9937).
            # Holders that already own their blocks can finish and release
            # memory without a new allocation, so let the unseeded ones drain
            # first - even when a seeded holder is queued. A seeded holder may
            # still need a block, and solo-admitting it would hide a holder that
            # could have made progress (P2 on #9937).
            drain_unit = [
                holder for holder in self._runnable_kv_holders(seeded=False) if not self._paired_with_seeded(holder)
            ]
            # A drain step that scheduled nothing means the selected holders
            # could not allocate; give the seeded holder the next step instead,
            # and vice versa (review P2 on #9937).
            if getattr(self, "_isolation_drain_stalled", False):
                drain_unit = []
            promoted = None
            if drain_unit:
                drain_kv = True
            else:
                promoted = self._promote_seeded_request(queues=("kv_holding",))
                if promoted is None:
                    promoted = self._promote_seeded_request(queues=("waiting",))
            if promoted is not None:
                solo_queue, solo_request = promoted
                unit = self._isolation_unit(solo_request)
                if unit is not None:
                    # A CFG unit can straddle the two queues: the companion may
                    # already hold KV blocks while the seeded branch still waits.
                    # Gather both members so the unit is admitted together.
                    for item in unit:
                        member = cast(Request, item)
                        origin = next(
                            (
                                name
                                for name, queue in (("waiting", self.waiting), ("kv_holding", self.kv_holding_waiting))
                                if any(request.request_id == member.request_id for request in queue)
                            ),
                            None,
                        )
                        if origin is None:
                            unit = None
                            break
                        unit_origins.append((member, origin))
                if unit is None:
                    # Cannot isolate this unit safely; admit nothing instead of
                    # splitting it across a solo step.
                    seeded_defer, solo_queue, unit = True, None, None
                    unit_origins.clear()
                else:
                    solo_group = len(unit)

        # A solo step admits only the promoted unit (a CFG pair counts as one):
        # empty the *other* queue for this step so it cannot be admitted
        # alongside. A drain step keeps ``kv_holding_waiting`` and hides only
        # the fresh ``waiting`` queue.
        original_wait_queues = None
        if prefill_admission_deferred is None:
            prefill_admission_deferred = self._should_defer_waiting_admission()
        deferred = seeded_defer or coalesce_talker_refill or prefill_admission_deferred
        if deferred or solo_queue is not None or drain_kv:
            original_wait_queues = self.waiting, self.kv_holding_waiting
            if deferred:
                self.waiting = create_request_queue(self.policy)
                self.kv_holding_waiting = create_request_queue(self.policy)
            elif drain_kv:
                # Keep only the unseeded holders (a seeded holder must not join
                # their batch) and let them drain at the normal limit.
                self.kv_holding_waiting.remove_requests(drain_unit)
                restricted = create_request_queue(self.policy)
                for request in drain_unit:
                    restricted.add_request(request)
                self.kv_holding_waiting = restricted
                self.waiting = create_request_queue(self.policy)
            else:
                # Restrict the promoted queue to the isolation unit, not just
                # the cap: the queue is pre-built by `OmniCFGARScheduler` and a
                # cap wide enough for a pair would otherwise admit an unrelated
                # request that sits between its branches (#9937).
                restricted = create_request_queue(self.policy)
                for member, origin in unit_origins:
                    origin_queue = self.waiting if origin == "waiting" else self.kv_holding_waiting
                    origin_queue.remove_requests([member])
                    restricted.add_request(member)
                if solo_queue == "waiting":
                    self.waiting = restricted
                    self.kv_holding_waiting = create_request_queue(self.policy)
                else:
                    self.kv_holding_waiting = restricted
                    self.waiting = create_request_queue(self.policy)

        original_max_num_active_reqs = self.max_num_active_reqs
        # One limit, computed once: the solo cap must survive the async-chunk
        # reservation below (review on #9937). Paused streaming sessions are not
        # in ``running`` but upstream counts them against this limit, so the
        # solo budget is one executing slot on top of the parked ones -- without
        # that, an unrelated parked session would consume the slot and the
        # seeded request would never be admitted (review P2 on #9937).
        parked_streaming_sessions = int(getattr(self, "num_waiting_for_streaming_input", 0) or 0)
        parked_headroom = self._duplex_stage0_parked_headroom()
        active_cap = original_max_num_active_reqs + parked_headroom
        limit = (
            min(active_cap, solo_group + parked_streaming_sessions)
            if seeded_solo and not drain_kv and not seeded_defer
            else active_cap
        )
        async_chunk_transport = self._async_chunk_transport_enabled()
        reserved_running_slots = self._get_async_chunk_reserved_running_slots() if async_chunk_transport else 0
        if reserved_running_slots:
            limit = min(limit, max(0, original_max_num_active_reqs - reserved_running_slots) + parked_headroom)
        return _SeededIsolationStep(
            limit=limit,
            deferred=deferred,
            drain=drain_kv,
            solo=solo_queue is not None,
            saved_queues=original_wait_queues,
            unit_origins=unit_origins,
        )

    def _finish_seeded_isolation(self, step: _SeededIsolationStep, *, scheduled_any: bool) -> None:
        """Restore the queues and remember whether the step made progress."""
        saved = step.saved_queues
        if saved is not None:
            original_waiting, original_kv_holding = saved
            if step.unit_origins:
                # Restore by current KV ownership: upstream can move a waiting
                # request into `kv_holding_waiting` mid-step when it starts an
                # async KV load, so the recorded origin can be stale (review P2
                # on #9937).
                origins_by_member = {id(member): origin for member, origin in step.unit_origins}
                holds_kv_blocks = getattr(self, "_holds_kv_blocks", None)
                for leftover in (*self.waiting, *self.kv_holding_waiting):
                    if holds_kv_blocks is not None:
                        target = original_kv_holding if holds_kv_blocks(leftover) else original_waiting
                    else:
                        origin = origins_by_member.get(id(leftover))
                        target = original_kv_holding if origin == "kv_holding" else original_waiting
                    target.prepend_requests([leftover])
            else:
                if self.waiting is not original_waiting:
                    original_waiting.prepend_requests(self.waiting)
                if self.kv_holding_waiting is not original_kv_holding:
                    original_kv_holding.prepend_requests(self.kv_holding_waiting)
            self.waiting, self.kv_holding_waiting = saved
        self._restore_omni_wait_queues()
        if not step.deferred:
            if step.drain:
                # Remember a stalled drain so the next step promotes the seeded
                # holder instead of repeating the failing allocation.
                self._isolation_drain_stalled = not scheduled_any
            elif step.solo:
                self._isolation_drain_stalled = False

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        _ensure_pd_transfer_state(self)
        self._finish_pd_terminal_receives()
        # Remove FINISHED_ABORTED requests before the upstream scheduler sees
        # them. Upstream vllm raises RuntimeError on this status; omni allows
        # async abort (e.g. client disconnect during TTS streaming) to leave
        # requests in the waiting/running queues temporarily.
        self._drop_aborted_queued_requests()
        self._process_pending_omni_inputs(model_mode="ar")
        self._drop_aborted_queued_requests()
        self._resync_streaming_input_counter()
        blocked_text_requests = self._find_text_input_waits()
        coalescing_enabled = bool(getattr(self, "_generation_max_wait_s", 0.0) and self._generation_min_batch_size > 1)
        # Talker K-frame guard: a step whose decode spans would be uneven
        # (mixed prefill+decode rows, or a first-step decode joining a
        # steady-state K-step request) must not carry the K-step drafts --
        # the multi-frame loop requires uniform decode spans and the runner
        # refuses the rest.
        prefill_admission_deferred = self._should_defer_waiting_admission()
        coalesce_talker_refill = self._should_coalesce_talker_refill()
        if coalesce_talker_refill:
            logger.info_once("MiniCPM-o Talker coalesced a refill for one K-step")
        self._last_talker_refill_deferred = coalesce_talker_refill
        if not coalesce_talker_refill and not coalescing_enabled:
            self._drop_talker_drafts_if_prefill_pending(prefill_admission_deferred=prefill_admission_deferred)

        step = self._begin_seeded_isolation(
            coalesce_talker_refill=coalesce_talker_refill,
            prefill_admission_deferred=prefill_admission_deferred,
        )
        original_max_num_active_reqs = self.max_num_active_reqs
        self.max_num_active_reqs = step.limit
        text_input_waits = None
        scheduled_any = False
        original_token_budget = self.max_num_scheduled_tokens if coalescing_enabled else None
        held_terminal_steps = self._hold_minicpmo45_terminal_steps()

        # [OmniDTPS] Reorder waiting by task-type priority before admission.
        # No-op when self._dtps is None (non-AR+DiT or disabled).
        if self._dtps is not None:
            self._dtps.maybe_reorder_waiting(self.waiting, self.running)
        # Hold requests draining a pending hybrid checkpoint pause_and_park out of
        # new token scheduling until their <=1 in-flight step settles.
        ckpt_coord_pre = getattr(self, "_hybrid_checkpoint_coordinator", None)
        paused_ckpt_reqs: list[Request] = []
        if ckpt_coord_pre is not None and ckpt_coord_pre.pending_pause_request_ids():
            paused_ids = set(ckpt_coord_pre.pending_pause_request_ids())
            paused_ckpt_reqs = [r for r in self.running if r.request_id in paused_ids]
            if paused_ckpt_reqs:
                self.running = [r for r in self.running if r.request_id not in paused_ids]
        if self._preemption_reserve is not None:
            self._preemption_reserve.begin_step()
        try:
            text_input_waits = self._prepare_text_input_waits(blocked_text_requests)
            defer_generation = False
            if coalescing_enabled:
                # Isolation owns solo and drain steps. Count only the queues
                # left eligible by isolation and the streaming-input gate.
                if step.solo or step.drain or step.deferred:
                    self._generation_batch_deadline = None
                else:
                    defer_generation = self._should_defer_ar_generation(self._get_ar_coalescing_ready_request_ids())
                if defer_generation:
                    self.max_num_scheduled_tokens = 0
            if coalesce_talker_refill or (coalescing_enabled and not defer_generation):
                self._drop_talker_drafts_if_prefill_pending(prefill_admission_deferred=prefill_admission_deferred)
            scheduler_output = super().schedule(throttle_prefills)
            scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", None)
            if scheduled_tokens is None and isinstance(scheduler_output, dict):
                scheduled_tokens = scheduler_output.get("num_scheduled_tokens")
            scheduled_any = bool(scheduled_tokens)
        finally:
            if paused_ckpt_reqs:
                self.running.extend(paused_ckpt_reqs)
            if original_token_budget is not None:
                self.max_num_scheduled_tokens = original_token_budget
            self._restore_text_input_waits(text_input_waits)
            self._release_minicpmo45_terminal_holds(held_terminal_steps)
            self.max_num_active_reqs = original_max_num_active_reqs
            self._finish_seeded_isolation(step, scheduled_any=scheduled_any)

        window_ops = (
            self._window_policy.on_schedule(self.requests, scheduler_output) if self._window_policy is not None else []
        )

        # Backstop: a step built without ``_update_after_schedule`` (nothing
        # booked, so nothing to reconcile) still leaves here uniform. On the
        # booking paths the rewrite already ran ahead of the booking and this
        # call finds uniform spans and returns.
        self._enforce_kstep_span_uniformity(scheduler_output)
        self._postprocess_omni_schedule_output(
            scheduler_output,
            include_cached_payloads=True,
        )
        self._attach_text_input_updates(scheduler_output)
        finished_reqs = self.get_finished_requests_needing_kv_transfer()

        # Emit armed hybrid checkpoint save ops for any request finishing segment prefill this step.
        ckpt_coord = getattr(self, "_hybrid_checkpoint_coordinator", None)
        if ckpt_coord is not None:
            from vllm_omni.core.sched.hybrid_checkpoint import HybridCheckpointError

            for req_id, num_sched in scheduler_output.num_scheduled_tokens.items():
                req = self.requests.get(req_id)
                if req is not None and num_sched > 0:
                    try:
                        ckpt_coord.emit_save_op_if_segment_prefill_complete(
                            req,
                            post_step_computed_tokens=req.num_computed_tokens,
                        )
                    except HybridCheckpointError as exc:
                        logger.error("[Omni] %s: %s; skipping hybrid checkpoint save", req_id, exc)
            checkpoint_ops = ckpt_coord.drain_ops()
        else:
            checkpoint_ops = []

        # Wrap in omni scheduler output to carry transfer metadata.
        omni_output = self._wrap_omni_scheduler_output(
            scheduler_output,
            finished_requests_needing_kv_transfer=finished_reqs,
            requests_needing_kv_recv=[
                rid for rid, r in self.requests.items() if getattr(r, "pd_continuation", None) is not None
            ],
        )
        async_scheduling = bool(getattr(getattr(self, "scheduler_config", None), "async_scheduling", False))
        if not async_scheduling:
            scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
            if isinstance(scheduled_tokens, dict):
                receive_only = {
                    rid
                    for rid, num in scheduled_tokens.items()
                    if num > 0 and getattr(self.requests.get(rid), "_pd_kv_pending", False)
                }
                if receive_only and isinstance(omni_output, dict):
                    omni_output["pd_receive_only_req_ids"] = receive_only
                elif receive_only and hasattr(omni_output, "pd_receive_only_req_ids"):
                    omni_output.pd_receive_only_req_ids = receive_only
        if window_ops:
            omni_output.duplex_carry_ops = window_ops
        if checkpoint_ops:
            omni_output.omni_checkpoint_ops = checkpoint_ops
        return omni_output

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        _ensure_pd_transfer_state(self)
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        prompt_token_id_logprobs_dict = getattr(model_runner_output, "prompt_token_id_logprobs_dict", {})
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        mm_outputs = getattr(model_runner_output, "multimodal_outputs", None)
        capture_outputs = getattr(model_runner_output, "action_capture_payloads", None)
        capture_expected_flags = getattr(model_runner_output, "action_capture_expected", None)
        inter_stage_outputs = getattr(model_runner_output, "inter_stage_outputs", None)
        # Token-only processors need sampled IDs even without a tensor payload.
        processor = getattr(getattr(self, "chunk_transfer_adapter", None), "custom_process_next_stage_input_func", None)
        requires_token_updates = (
            getattr(processor, "requires_token_updates", False) is True
            or getattr(processor, "_requires_full_token_history", False) is True
        )
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = getattr(model_runner_output, "ec_connector_output", None)
        cudagraph_stats: CUDAGraphStat | None = model_runner_output.cudagraph_stats

        # Every GPU write enqueued by this and earlier steps has completed, so
        # it is safe to return deferred-free blocks to the pool. This is the
        # update-side half of the upstream v0.28 deferred-free fence; the schedule
        # half advances sched_step_seq inside super().schedule().
        # getattr: __new__-constructed test schedulers carry no
        # defer_block_free attribute.
        if (
            getattr(self, "defer_block_free", False)
            # getattr again: SchedulerOutput is mocked field-by-field in the
            # scheduler unit tests, and dataclass fields without defaults are
            # invisible to MagicMock(spec=...).
            and getattr(scheduler_output, "total_num_scheduled_tokens", 0) > 0
        ):
            self.processed_step_seq += 1
            self._drain_deferred_frees()
            # HiSparse async loads must wait for the same completed-step fence.
            if getattr(self, "defer_async_loads", False):
                self._drain_deferred_loads()

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        # Receive-only ack: clear the admission gate before the normal token
        # loop. A step that sampled nothing leaves the request running; the
        # next schedule can then issue the first decode forward.
        pd_kv_ready = getattr(model_runner_output, "pd_kv_ready_req_ids", None)
        pd_kv_ready_ids = set(pd_kv_ready or ())
        pd_kv_forwarded_ids = set(getattr(model_runner_output, "pd_kv_forwarded_req_ids", ()) or ())
        if pd_kv_ready_ids:
            logger.debug(
                "PD receive-only ack reqs=%s forwarded=%s",
                sorted(pd_kv_ready_ids),
                sorted(pd_kv_forwarded_ids),
            )
        if pd_kv_ready:
            for req_id in pd_kv_ready:
                request = self.requests.get(req_id)
                if request is not None:
                    request._pd_kv_pending = False
                    # The receive-only step consumed one scheduling slot but
                    # sampled nothing. Restore the logical frontier so the next
                    # forward starts at y1, not at y1+1.
                    if getattr(request, "pd_continuation", None) is not None and req_id not in pd_kv_forwarded_ids:
                        request.num_computed_tokens = request.pd_continuation.prompt_len
        # Updates dropped on arrival precede outputs of any later update.
        dropped_reply_ids = OmniARScheduler._emit_dropped_streaming_update_outputs(self, outputs)
        for client_index, output in getattr(self, "_pd_completed_outputs", []):
            outputs[client_index].append(output)
        self._pd_completed_outputs = []
        spec_decoding_stats: SpecDecodingStats | None = None

        failed_kv_load_req_ids: set[str] = set()
        if kv_connector_output and getattr(kv_connector_output, "failed_recving", None):
            # Upstream d43bb2f37f (HiSparse #53781): a receive failure is
            # reported per request identity, so hybrid / multi-pool layouts
            # whose numeric block ids overlap fail closed instead of recovering
            # the wrong request. The helper returns an empty set when the
            # failure is being recomputed, matching _handle_failed_kv_load_outputs.
            failed_kv_load_req_ids.update(self._handle_failed_recving(kv_connector_output.failed_recving))
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids.update(
                self._handle_invalid_blocks(
                    kv_connector_output.invalid_block_ids,
                    num_scheduled_tokens,
                )
            )

        # Pre-process KV extraction acks so that the per-request loop below
        # can see up-to-date active_kv_transfers state and emit kv_ready
        # signals while requests are still alive (before any deferred stop).
        kv_extracted_ids = getattr(model_runner_output, "kv_extracted_req_ids", None)
        if kv_extracted_ids:
            for req_id in kv_extracted_ids:
                try:
                    self.active_kv_transfers.discard(req_id)
                    req = self.requests.get(req_id)
                    if req is not None and not req.is_finished():
                        outputs[req.client_index].append(
                            OmniEngineCoreOutput(
                                request_id=req_id,
                                new_token_ids=[],
                                kv_transfer_params={"kv_ready": True},
                            )
                        )
                    # EXIT: extraction ack ends the wait — carry the duration.
                    # req is still alive here (the del happens in the cleanup
                    # loop below); skip if it was already freed upstream.
                    if req is not None:
                        self._emit_kv_wait_output(outputs, req_id, req)
                except Exception:
                    init_logger(__name__).exception("Failed to pre-process KV extraction for %s", req_id)

        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        # The per-request emit policy only varies with stop/control state: look the config up once.
        emit_every_step: bool | None = None
        spec_decode_tokens = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        # Plain decode rows (one sampled token, nothing but the token and the
        # step's audio to publish) take a short path below when this step
        # carries none of the features the general path handles.
        fast_decode = not (
            failed_kv_load_req_ids
            or spec_decode_tokens
            or getattr(self, "kv_transfer_criteria", None)
            or self.chunk_transfer_adapter is not None
            or getattr(self, "_native_resumable", False)
            or getattr(self, "is_mm_encoder_only", False)
            or num_nans_in_logits is not None
            or prompt_logprobs_dict
            or prompt_token_id_logprobs_dict
            or pooler_outputs
        )
        new_prompt_len_snapshot = self._new_prompt_len_snapshot
        # Unit-test stubs (SimpleNamespace, MagicMock, __new__) carry no real
        # map and never take the MiniCPM-o terminal-row path.
        terminal_rows = getattr(self, "_minicpmo45_terminal_rows", None)
        if not isinstance(terminal_rows, dict):
            terminal_rows = None
        # One processor call per step when the next-stage processor has an
        # opted-in batch form (``per_step_batch``; it needs per-request finish
        # flags, not step tokens).
        batch_saves: list[dict[str, Any]] | None = (
            []
            if inspect.isfunction(
                getattr(self.chunk_transfer_adapter, "custom_process_next_stage_input_batch_func", None)
            )
            and not requires_token_updates
            else None
        )
        # The worker's output order follows its batch, not num_scheduled_tokens.
        # ModelRunnerOutput.req_id_to_index was dropped upstream; derive the
        # row index from req_ids like the pin's scheduler does.
        req_indices = {req_id: i for i, req_id in enumerate(model_runner_output.req_ids)}
        window_policy = getattr(self, "_window_policy", None)
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            if num_tokens_scheduled <= 0:
                # A zero-token schedule entry used to die on the bare assert
                # below with no context. Report which request and in what state
                # first; the assert still fires.
                _r = self.requests.get(req_id)
                _spec = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
                logger.error(
                    "SCHED0 zero-token schedule: req=%s n=%s spec_tokens=%s status=%s "
                    "num_computed=%s num_output_placeholders=%s finished=%s all_entries=%s",
                    req_id,
                    num_tokens_scheduled,
                    _spec,
                    getattr(_r, "status", None),
                    getattr(_r, "num_computed_tokens", None),
                    getattr(_r, "num_output_placeholders", None),
                    None if _r is None else _r.is_finished(),
                    dict(list(num_scheduled_tokens.items())[:8]),
                )
            assert num_tokens_scheduled > 0
            request = self.requests.get(req_id)
            if request is not None:
                # Settle the in-flight tokens counted in schedule().
                # Must happen before the skips below — failed-KV-load and
                # already-finished requests were incremented too, and the two
                # readers (allocate_slots, _connector_finished) clamp with
                # max(0, computed - in_flight), so a leaked counter silently
                # freezes sliding-window block freeing.
                request.num_in_flight_tokens -= num_tokens_scheduled
            # vLLM 0.27 (a0c092ee72) removed the async_tokens_to_discard
            # handling from the upstream scheduler and replaced it with the
            # num_stale_output_tokens/is_stale mechanism. Omni's discard
            # sites (segment stop, streaming-session replacement) record the
            # in-flight share here; the delayed outputs are dropped below
            # instead of decrementing num_output_placeholders (which the
            # discard zeroed) and underflowing the upstream assert.
            output_is_stale = False
            if request is not None and request.num_stale_output_tokens > 0:
                output_is_stale = True
                request.num_stale_output_tokens -= num_tokens_scheduled
                assert request.num_stale_output_tokens >= 0
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # Skip requests that were recovered from KV load failure
                continue
            if request is None or request.is_finished():
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism or async scheduling).
                continue
            if (req_id in pd_kv_ready_ids and req_id not in pd_kv_forwarded_ids) or (
                getattr(request, "_pd_kv_pending", False) and req_id not in req_indices
            ):
                # Receive-only admission step: the worker returned ack only
                # and no row for this request. Its frontier was restored above;
                # do not try to index a nonexistent sampled-token row.
                continue
            if req_id not in req_indices:
                logger.error(
                    "PD missing runner row: req=%s output_reqs=%s scheduled=%s pd_ready=%s pending=%s status=%s",
                    req_id,
                    model_runner_output.req_ids,
                    list(num_scheduled_tokens),
                    sorted(pd_kv_ready_ids),
                    getattr(request, "_pd_kv_pending", None),
                    getattr(request, "status", None),
                )
                continue
            req_index = req_indices[req_id]
            generated_token_ids = sampled_token_ids[req_index] if sampled_token_ids else []
            terminal_row = terminal_rows.get(req_id) if terminal_rows else None
            if terminal_row is not None:
                # The final token is already committed: keep this forward's
                # rows, never its sample. The placeholder belongs to the last
                # step in flight, so release it once nothing is in flight.
                generated_token_ids = []
                if request.num_in_flight_tokens < 0:
                    logger.warning(
                        "MiniCPM-o request %s: negative in-flight token count %d",
                        request.request_id,
                        request.num_in_flight_tokens,
                    )
                if request.num_in_flight_tokens <= 0:
                    request.num_output_placeholders = 0
                    request.num_output_placeholder_steps = 0

            stale_async_tokens = int(getattr(request, "async_tokens_to_discard", 0) or 0)
            async_output_is_stale = bool(generated_token_ids and stale_async_tokens > 0)
            if async_output_is_stale:
                # Drain this marker even when the same frame also belongs to
                # the scheduled-token stale window below. Both accounting
                # domains must consume the old frame before new output passes.
                request.async_tokens_to_discard = max(0, stale_async_tokens - len(generated_token_ids))

            native_resumable_output = getattr(self, "_native_resumable", False) and getattr(
                request, "_omni_native_resumable_sender", request.resumable
            )
            if native_resumable_output:
                request._omni_native_resumable_sender = True
            if async_output_is_stale or (output_is_stale and request.drop_stale_output):
                if native_resumable_output:
                    self._pending_chunk_commits.append(OmniChunkCommit(req_id, [], discard=True))
                # Output of a step scheduled before the request's in-flight
                # tokens were discarded (segment stop / session replacement).
                # num_computed_tokens was rolled back at the discard site, so
                # this output must not be appended or emitted.
                # A pending terminal row's output appends nothing, and the output
                # cache already counts its row as delivered and trims it from the
                # recompute, so its row is published here instead.
                if async_output_is_stale or terminal_row is None or not self._minicpmo45_output_cache_trims():
                    continue

            scheduled_spec_token_ids = spec_decode_tokens.get(req_id) if spec_decode_tokens else None
            if (
                not output_is_stale
                and (generated_token_ids or scheduled_spec_token_ids)
                and getattr(request, "num_output_placeholder_steps", 0) > 0
            ):
                request.num_output_placeholder_steps -= 1

            status_before_stop = request.status
            sampling_validation_failed = False
            model_error = (getattr(model_runner_output, "request_errors", None) or {}).get(req_id)
            if model_error is None and req_id in getattr(model_runner_output, "invalid_logits_req_ids", ()):
                model_error = "Sampling received a row with no finite logits"
            if model_error is not None:
                request.status = RequestStatus.FINISHED_ERROR
                request.stop_reason = model_error
                request.resumable = False
                generated_token_ids = []
                sampling_validation_failed = True
            pre_updated = None
            if (
                fast_decode
                and generated_token_ids
                and not output_is_stale
                and not (self._hold_payloadless_outputs and not (mm_outputs and mm_outputs[req_index]))
                and not request.has_encoder_inputs
                and not request.use_structured_output
                and request.sampling_params is not None
                and request.sampling_params.num_logprobs is None
                and not request.pooling_params
            ):
                new_token_ids, stopped = self._update_request_with_output(request, generated_token_ids)
                if not stopped:
                    if window_policy is not None:
                        window_policy.observe_progress(request)
                    prefill_stats = request.take_prefill_stats()
                    if prefill_stats is not None:
                        prefill_stats.finalize(self.kv_cache_manager.estimate_cached_tokens(request))
                    if emit_every_step is None:
                        emit_every_step = _should_emit_engine_output(
                            self.vllm_config.model_config, stopped=False, has_control=False
                        )
                    capture_output = capture_outputs[req_index] if capture_outputs else None
                    capture_expected = bool(capture_expected_flags[req_index]) if capture_expected_flags else False
                    # A step that sampled a capture unit is emitted even when the
                    # model otherwise withholds per-step outputs: the ledger ingests
                    # per delivery and a dropped step is a lost unit.
                    if emit_every_step or capture_output is not None or capture_expected:
                        OmniSchedulerMixin._append_request_output(
                            self,
                            outputs,
                            request,
                            new_token_ids=new_token_ids,
                            multimodal_output=mm_outputs[req_index] if mm_outputs else None,
                            action_capture_payload=capture_output,
                            action_capture_expected=capture_expected,
                            stop_reason=request.stop_reason,
                            prefill_stats=prefill_stats,
                            num_nans_in_logits=request.num_nans_in_logits,
                            new_prompt_len_snapshot=new_prompt_len_snapshot.get(req_id),
                            num_generation_tokens=_num_generation_tokens(request),
                        )
                    continue
                # Stopped this step: the general path below finishes the request.
                pre_updated = new_token_ids, stopped
            new_logprobs = None

            # Validate before mutating request token state. A bad runner output
            # is request-local: terminate only this request and keep processing
            # the rest of the batch.
            if (
                generated_token_ids
                and request.sampling_params is not None
                and request.sampling_params.num_logprobs is not None
            ):
                try:
                    new_logprobs = _slice_sampled_logprobs(logprobs, req_index, generated_token_ids)
                except SampledLogprobContractError as exc:
                    logger.error("Invalid AR sampled-token logprobs for request %s: %s", req_id, exc)
                    request.status = RequestStatus.FINISHED_ERROR
                    request.stop_reason = str(exc)
                    request.resumable = False
                    generated_token_ids = []
                    sampling_validation_failed = True

            # Accepted drafts of this step's own output: each was an input with its own row.
            accepted_inputs = 0
            if scheduled_spec_token_ids and generated_token_ids:
                num_draft_tokens = len(scheduled_spec_token_ids)
                num_accepted = len(generated_token_ids) - 1
                accepted_inputs = 0 if output_is_stale else num_accepted
                num_rejected = num_draft_tokens - num_accepted
                # num_computed_tokens represents the number of tokens
                # processed in the current step, considering scheduled
                # tokens and rejections. If some tokens are rejected,
                # num_computed_tokens is decreased by the number of rejected
                # tokens.
                if not output_is_stale:
                    if request.num_computed_tokens > 0:
                        request.num_computed_tokens -= num_rejected
                    # If async scheduling, num_output_placeholders also includes
                    # the scheduled spec tokens count and so is similarly adjusted.
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= num_rejected
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=max(num_accepted, 0),
                    # Upstream takes ``num_verified_tokens`` and no ``request_id``; like its
                    # out-of-tree-runner fallback, verified == scheduled drafts.
                    num_verified_tokens=num_draft_tokens,
                )
            elif self._talker_kstep_armed() and scheduled_spec_token_ids and sampled_token_ids:
                # This request had drafts scheduled but its row
                # came back with no generated tokens while the step itself
                # sampled (a logprob-contract failure emptied the row above,
                # the rejection sampler dropped every token, ...). The draft
                # tokens were counted as computed but none of them will ever
                # produce output, so roll them back -- otherwise the next
                # step schedules a negative count and the engine stalls.
                # NOTE the guard on `scheduled_spec_token_ids`: upstream takes
                # it from `.get(req_id)` and a request with no drafts this
                # step gets None -- an empty row without drafts is normal
                # (a non-final prefill chunk produces no tokens) and upstream
                # skips it; the guard above keeps that path intact. The
                # rollback semantics are verified for the Talker K-step loop
                # only, hence the armed gate: a non-K-step spec-decode stage
                # keeps upstream's own handling of the empty-row case.
                # A prefill-chunk row is different: the chunk's prompt tokens
                # did land in the KV cache, so only the D drafts roll back
                # (the base token stays advanced).
                # A pure-decode row that came back empty rolls the base token
                # back too -- schedule() optimistically advanced all scheduled
                # tokens and not one of them produced output. A *short* row is
                # not this branch: a step the multi-frame loop declined emits
                # one accepted token through the branch above, where the
                # engine's own accounting (``num_accepted = len(generated) -
                # 1``) keeps the base token and rolls back only the drafts.
                _drafts = len(scheduled_spec_token_ids)
                _scheduled = num_tokens_scheduled
                _prev_computed = request.num_computed_tokens - _scheduled
                _prompt_len = (
                    len(request.prompt_token_ids) if getattr(request, "prompt_token_ids", None) is not None else 0
                )
                _is_prefill_row = _prev_computed < _prompt_len
                _rollback = _drafts if _is_prefill_row else min(_scheduled, _drafts + 1)
                logger.error(
                    "K-step: request %s returned an empty row on a %s step "
                    "(scheduled=%s drafts=%s computed=%s prompt_len=%s); "
                    "rolling back %s. An empty decode row is never expected "
                    "from the verify path -- this log is the stall signature.",
                    req_id,
                    "prefill" if _is_prefill_row else "decode",
                    _scheduled,
                    _drafts,
                    request.num_computed_tokens,
                    _prompt_len,
                    _rollback,
                )
                if request.num_computed_tokens >= _rollback:
                    request.num_computed_tokens -= _rollback
                if request.num_output_placeholders >= _rollback:
                    request.num_output_placeholders -= _rollback

            # Free encoder inputs only after the step has actually executed.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

            stopped = sampling_validation_failed
            is_segment_finished = False
            output_segment_generation = _segment_generation_of(request)
            finished = False
            finish_on_next_stop = False
            enqueued_finish_on_next_stop = False
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            mm_output = mm_outputs[req_index] if mm_outputs else None
            capture_output = capture_outputs[req_index] if capture_outputs else None
            capture_expected = bool(capture_expected_flags[req_index]) if capture_expected_flags else False
            inter_stage_output = inter_stage_outputs[req_index] if inter_stage_outputs else None
            if sampling_validation_failed:
                pooler_output = mm_output = inter_stage_output = None
            kv_transfer_params = None
            ec_transfer_params = None
            finish_reason = None
            routed_experts = None

            # Decode the pooling output before stop handling so a decoder
            # failure finishes the request with FinishReason.ERROR (500).
            try:
                pooling_output_payload = self._maybe_decode_pooling_output(request, pooler_output)
            except Exception as exc:
                logger.exception("[pooling] decoder hook failed for request %s", req_id)
                pooling_output_payload = None
                request.status = RequestStatus.FINISHED_ERROR
                request.stop_reason = f"pooling output decode failed: {exc}"
                request.resumable = False

            # Check for stop and update request status.
            if pre_updated is not None:
                new_token_ids, stopped = pre_updated
            elif new_token_ids:
                num_sampled_tokens = len(new_token_ids)
                if output_is_stale:
                    new_token_ids, stopped = self._update_request_with_output(request, new_token_ids, is_stale=True)
                else:
                    new_token_ids, stopped = self._update_request_with_output(request, new_token_ids)
                if new_logprobs is not None and len(new_token_ids) < num_sampled_tokens:
                    # A mid-step stop (e.g. spec-decode tokens sampled past
                    # EOS) trims new_token_ids after the validation slice
                    # above; re-slice so the emitted logprob rows stay 1:1
                    # with the emitted tokens, as upstream vLLM does by
                    # slicing after the trim.
                    new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                if request.status != RequestStatus.FINISHED_ERROR:
                    request.status = RequestStatus.FINISHED_STOPPED
                stopped = True
            elif (
                # Upstream parity: an encoder-only instance publishes
                # embeddings instead of sampling, so it stops as soon as the
                # whole prompt is consumed. Encoder inputs are never scheduled
                # past a multi-modal item the encoder cache could not admit, so
                # a consumed prompt also means every item in it was encoded.
                # getattr: upstream Scheduler.__init__ sets is_mm_encoder_only,
                # but SimpleNamespace/__new__ unit-test stubs may not carry it.
                getattr(self, "is_mm_encoder_only", False) and request.num_computed_tokens >= request.num_prompt_tokens
            ):
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            if window_policy is not None and not output_is_stale and not sampling_validation_failed:
                window_policy.observe_progress(request)

            if terminal_row is not None:
                stopped = self._finish_minicpmo45_terminal_row(
                    request, terminal_row, inter_stage_output if inter_stage_output is not None else mm_output
                )
            elif stopped and not sampling_validation_failed and terminal_rows is not None:
                stopped = self._defer_minicpmo45_terminal_row(
                    request,
                    preempted=status_before_stop == RequestStatus.PREEMPTED,
                    final_was_input=0 < len(new_token_ids) <= accepted_inputs,
                )

            # If criteria returns True, it means we must STOP the request.
            # If criteria returns False, it might have triggered a background
            # transfer (e.g. prefill finished / special token) but continues decoding.
            if not stopped and self._process_kv_transfer_trigger(request, new_token_ids):
                stopped = True

            if OmniSchedulerMixin._reject_invalid_grammar_tokens(self, request, new_token_ids):
                stopped = True

            # Finalize prefill stats BEFORE stop handling (upstream v0.28
            # order): _free_request below releases the KV blocks, after which
            # estimate_cached_tokens(request) reports 0. kv_transfer_params is
            # omitted from the emission predicate here because it only becomes
            # non-None when stopped is already True.
            prefill_stats = None
            if new_token_ids or mm_output is not None or pooler_output is not None or stopped:
                prefill_stats = request.take_prefill_stats()
                if prefill_stats is not None:
                    prefill_stats.finalize(self.kv_cache_manager.estimate_cached_tokens(request))

            confirmed_num_computed_tokens = None
            boundary_generation = None
            # Only when this step might save. Read additional_information
            # before _free_request rewrites it.
            omits_chunk_transfer = False
            if self.chunk_transfer_adapter is not None and (
                inter_stage_output is not None or (new_token_ids and requires_token_updates) or stopped
            ):
                omits_chunk_transfer = self._request_omits_chunk_transfer_to_next_stage(request)
            # Capture before resumable stop handling can clear token history.
            num_generation_tokens = _num_generation_tokens(request)
            processor_request = request
            if stopped:
                # Last sentence: this 2150 is the Code2Wav request terminal.
                # Mixin copies the stamp onto the parked session; also read the
                # last sentence's additional_information in case that copy
                # missed the wire shape. Only this stamp may force a request
                # finish — a bare 2150 is still a segment park for other models.
                finish_on_next_stop = _request_finishes_on_next_stop(request)
                if finish_on_next_stop:
                    request.resumable = False
                if (
                    request.resumable
                    and self.chunk_transfer_adapter is not None
                    and getattr(self.chunk_transfer_adapter, "uses_dflash", False) is True
                ):
                    processor_request = self.chunk_transfer_adapter._snapshot_processor_request(request)
                if self.chunk_transfer_adapter is not None:
                    confirmed_num_computed_tokens = self.chunk_transfer_adapter._confirmed_num_computed_tokens(request)
                if (
                    getattr(self, "aux_output_connector", None) is not None
                    and (aux_output := model_runner_output.aux_output_connector_output) is not None
                ):
                    routed_experts = self.aux_output_connector.take_output(request, aux_output)

                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                # Capture before ``_handle_stopped_request``: a queued
                # StreamingUpdate in the same step bumps generation, and this
                # park's eco must keep the generation that just stopped.
                output_segment_generation = _segment_generation_of(request)
                if self.chunk_transfer_adapter is not None:
                    boundary_generation = 0 if output_segment_generation is None else output_segment_generation
                finished = self._handle_stopped_request(request)
                is_segment_finished = not finished
                if finished:
                    request.resumable = False
                    if self._native_data_plane:
                        self._pending_data_plane_terminal_req_ids.add(req_id)
                if not finished:
                    # for streaming input request only
                    if self.chunk_transfer_adapter:
                        if self.vllm_config.model_config.stage_id != 0:
                            # Only a connector-fed receiver in native duplex can
                            # poll the next segment without an external update.
                            # Sender-only and turn-mode stages remain parked.
                            self._resume_downstream_chunk_receiver(request)
                    outstanding_async_tokens = request.num_output_placeholders
                    # Always record the discard signal (0 when nothing is in
                    # flight). Upstream a0c092ee72 removed the
                    # `async_tokens_to_discard` default from `Request`; it
                    # remains an omni-only signal set here on every segment
                    # stop, so a stop with no outstanding placeholders
                    # explicitly records 0.
                    request.async_tokens_to_discard = outstanding_async_tokens
                    # Seed the stale share in SCHEDULED-token units:
                    # num_in_flight_tokens is exactly the unreported steps'
                    # num_tokens_scheduled sum (settled per frame at the top
                    # of this loop), and the drain subtracts each arriving
                    # frame's num_tokens_scheduled — commensurable by
                    # construction, so pre-discard frames drain to exactly
                    # zero. Seeding from num_output_placeholders swallowed
                    # valid new-segment frames or underflowed the drain
                    # assert whenever placeholder counts diverged from
                    # scheduled counts (spec drafts, in-flight prefill).
                    # Assign, never accumulate: _handle_stopped_request above
                    # may already have fenced the same in-flight tokens through
                    # a queued streaming update, and adding twice swallows the
                    # next duplex unit's listen/speak under async scheduling.
                    if request.num_in_flight_tokens > 0:
                        request.drop_stale_output = True
                        request.num_stale_output_tokens = request.num_in_flight_tokens
                    if outstanding_async_tokens > 0:
                        # Discard only outputs that are already in flight and
                        # roll back their optimistic computed-token accounting.
                        request.num_computed_tokens -= outstanding_async_tokens
                        request.num_output_placeholders = 0
                        request.num_output_placeholder_steps = 0
                    request.spec_token_ids = []
                    request._output_token_ids.clear()
                if finished:
                    # Last-sentence terminal: enqueue the vocoder chunk *before*
                    # ``_free_request``. Saving after free drops that chunk
                    # (#6670); Code2Wav then parks on the last segment until the
                    # client times out. Immediate ``save_async``, not
                    # ``batch_saves``: the batch flush runs after this loop.
                    if finish_on_next_stop and self.chunk_transfer_adapter is not None and not omits_chunk_transfer:
                        _enqueue_last_sentence_chunk(
                            self,
                            request,
                            inter_stage_output,
                            scheduler_output,
                            req_id,
                            is_segment_finished=is_segment_finished,
                            new_token_ids=new_token_ids,
                            confirmed_num_computed_tokens=confirmed_num_computed_tokens,
                        )
                        enqueued_finish_on_next_stop = True
                    kv_transfer_params, ec_transfer_params = self._free_request(request)
                    params = request.sampling_params
                    if (
                        params is not None
                        and getattr(request, "pd_continuation", None) is None
                        and is_pd_prefill_params(params)
                        and needs_pd_rng_state(params)
                    ):
                        # v0.34 MRv2 samples random draws with a pure (seed, pos)
                        # Philox stream, so no per-request generator state exists
                        # to hand off: the D-side stream is position-continuous
                        # with the P-side y1 anchor (seed shared by
                        # validate_pd_sampling; positions = num_computed + i).
                        # Carry an explicit state only when a runner produced one
                        # (e.g. a V1-era or generator-based backend); absence must
                        # not fail the handoff.
                        rng_state = (getattr(model_runner_output, "pd_rng_states", None) or {}).get(req_id)
                        if rng_state:
                            kv_transfer_params = {**(kv_transfer_params or {}), PD_RNG_STATE_KEY: rng_state}
                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
                elif status_before_stop == RequestStatus.WAITING_FOR_CHUNK:
                    # In async chunk mode, request may be in either queue.
                    # Remove from both to avoid stale queue entries.
                    stopped_running_reqs.add(request)
                    stopped_preempted_reqs.add(request)
                else:
                    stopped_preempted_reqs.add(request)

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
            has_stage_output = (
                bool(new_token_ids)
                or mm_output is not None
                or pooler_output is not None
                or capture_output is not None
                or capture_expected
                or kv_transfer_params
                or stopped
            )
            if (
                has_stage_output
                and not stopped
                and not mm_output
                and pooler_output is None
                and capture_output is None
                and not capture_expected
                and prefill_stats is None
                and new_logprobs is None
                and prompt_logprobs_tensors is None
                and prompt_token_id_logprobs is None
                and kv_transfer_params is None
                and request.num_nans_in_logits == 0
                and self._hold_payloadless_outputs
                and request.sampling_params is not None
                and not request.sampling_params.detokenize
            ):
                # Token-only step of a final audio stage: the client sees
                # nothing new, so carry the tokens on the next emitted output
                # instead of sending one output per decode step.
                self._held_token_ids.setdefault(req_id, []).extend(new_token_ids)
                has_stage_output = False
            if has_stage_output and emit_every_step is None and not stopped and kv_transfer_params is None:
                emit_every_step = _should_emit_engine_output(
                    self.vllm_config.model_config, stopped=False, has_control=False
                )
            if has_stage_output and (
                stopped
                or kv_transfer_params is not None
                or emit_every_step
                or capture_output is not None
                or capture_expected
            ):
                # Model history already contains y1; prepend it only to the emitted delta.
                new_token_ids = prepend_initial_output(request, new_token_ids, stopped)
                OmniSchedulerMixin._append_request_output(
                    self,
                    outputs,
                    request,
                    new_token_ids=new_token_ids,
                    finish_reason=finish_reason,
                    new_logprobs=new_logprobs,
                    new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                    prompt_token_id_logprobs=prompt_token_id_logprobs,
                    pooling_output=pooling_output_payload,
                    multimodal_output=mm_output,
                    action_capture_payload=capture_output,
                    action_capture_expected=capture_expected,
                    stop_reason=request.stop_reason,
                    prefill_stats=prefill_stats,
                    kv_transfer_params=kv_transfer_params,
                    ec_transfer_params=ec_transfer_params,
                    routed_experts=routed_experts,
                    num_nans_in_logits=request.num_nans_in_logits,
                    is_segment_finished=is_segment_finished,
                    segment_generation=output_segment_generation,
                    new_prompt_len_snapshot=self._new_prompt_len_snapshot.get(req_id),
                    num_generation_tokens=num_generation_tokens,
                )
                if terminal_row is not None and not stopped:
                    self._note_minicpmo45_emitted_own_row(terminal_row, mm_output)
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors
                assert prompt_token_id_logprobs is None

            if native_resumable_output:
                self._pending_chunk_commits.append(
                    OmniChunkCommit(
                        req_id,
                        list(new_token_ids),
                        segment_finished=is_segment_finished,
                        request_finished=finished,
                        discard=sampling_validation_failed,
                    )
                )

            if omits_chunk_transfer and inter_stage_output is not None:
                logger.warning(
                    "Skipping inter-stage chunk for request %s: "
                    "omni_final_stage_id=0 but inter_stage_output is present",
                    req_id,
                )
            if (
                self.chunk_transfer_adapter is not None
                and not omits_chunk_transfer
                and not enqueued_finish_on_next_stop
                and (
                    inter_stage_output is not None
                    or (new_token_ids and requires_token_updates)
                    or is_segment_finished
                    or finished
                )
            ):
                save_kwargs: _ChunkSaveKwargs = {
                    "new_token_ids": new_token_ids,
                    "confirmed_num_computed_tokens": confirmed_num_computed_tokens,
                }
                # Fixed at schedule(): a resumable stop may already have applied the
                # next chunk's update to the request (duplex session stats only).
                perf_chunk = OmniSchedulerMixin._duplex_step_chunk(self, scheduler_output, req_id)
                if isinstance(perf_chunk, tuple):
                    save_kwargs["duplex_perf_chunk"] = perf_chunk
                if is_segment_finished:
                    save_kwargs["segment_generation"] = boundary_generation
                if batch_saves is not None:
                    batch_saves.append(
                        {
                            "multimodal_output": inter_stage_output,
                            "request": request,
                            "is_segment_finished": is_segment_finished,
                            **save_kwargs,
                        }
                    )
                else:
                    if processor_request is not request and finished:
                        save_kwargs["force_request_finished"] = True
                    self.chunk_transfer_adapter.save_async(
                        inter_stage_output,
                        processor_request,
                        is_segment_finished,
                        **save_kwargs,
                    )

        if batch_saves and self.chunk_transfer_adapter is not None:
            self.chunk_transfer_adapter.save_async_batch(batch_saves)

        self._remove_stopped_requests_from_queues(
            stopped_running_reqs,
            stopped_preempted_reqs,
        )

        # Complete any 2-tick hybrid checkpoint pause_and_park drains once
        # their in-flight step finishes, and immediately apply deferred restores.
        ckpt_coord = getattr(self, "_hybrid_checkpoint_coordinator", None)
        if ckpt_coord is not None and ckpt_coord.pending_pause_request_ids():
            for paused_req_id in ckpt_coord.pending_pause_request_ids():
                paused_req = self.requests.get(paused_req_id)
                if paused_req is None:
                    continue
                was_parked = paused_req.status == RequestStatus.WAITING_FOR_STREAMING_REQ
                if ckpt_coord.finalize_parked_if_quiescent(paused_req):
                    if paused_req in self.running:
                        self.running.remove(paused_req)
                    if not was_parked:
                        self.num_waiting_for_streaming_input += 1
                    deferred = ckpt_coord.pop_deferred_restore(paused_req_id)
                    if deferred is not None:
                        self._apply_hybrid_checkpoint_restore(
                            paused_req,
                            restore_tag=deferred.tag,
                            expected_gen=deferred.expected_generation,
                            save_tag=deferred.save_tag_after,
                            enc_cursor=deferred.encoder_cursor,
                            new_prompt_token_ids=deferred.new_prompt_token_ids,
                            new_mm_features=deferred.new_mm_features,
                            arrival_time=deferred.arrival_time,
                            sampling_params=deferred.sampling_params,
                            perf_chunk=deferred.perf_chunk,
                            enqueue=True,
                        )
                    elif paused_req not in self.kv_holding_waiting:
                        self.kv_holding_waiting.add_request(paused_req)

        OmniSchedulerMixin._finish_error_requests(self, outputs)

        failed_requests = self._handle_failed_kv_load_outputs(
            failed_kv_load_req_ids,
            outputs,
        )
        self._emit_streaming_context_overflow_outputs(outputs)
        # Updates dropped at turn end follow the turn's final output.
        dropped_reply_ids.update(OmniARScheduler._emit_dropped_streaming_update_outputs(self, outputs))
        if self.chunk_transfer_adapter is not None:
            for request in failed_requests:
                self.chunk_transfer_adapter.cleanup_receiver(request.request_id)

        self._cleanup_kv_tracking(req.request_id for req in stopped_running_reqs | stopped_preempted_reqs)

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)

        # EC Connector: update state from worker-side EC connector output.
        # Use getattr for safety with test __new__/SimpleNamespace code paths.
        if getattr(self, "ec_connector", None) is not None and ec_connector_output:
            self.ec_connector.update_connector_output(ec_connector_output)

        kv_connector_stats = self._aggregate_kv_connector_stats(kv_connector_output)
        self._publish_kv_cache_events()

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {client_index: EngineCoreOutputs(outputs=outs) for client_index, outs in outputs.items()}

        self._attach_finished_request_sets(
            engine_core_outputs,
            synthesize_abort_outputs=True,
        )

        # Include external errors, control messages and synthetic aborts in the
        # same flush, after every output path has finished assembling its batch.
        if self._hold_payloadless_outputs:
            for client_output in engine_core_outputs.values():
                for output in client_output.outputs:
                    if id(output) in dropped_reply_ids:
                        continue
                    held = self._held_token_ids.pop(output.request_id, None)
                    if held:
                        output.new_token_ids = held + output.new_token_ids
                        output.is_coalesced = True

        self._attach_scheduler_stats(
            engine_core_outputs,
            spec_decoding_stats,
            kv_connector_stats,
            cudagraph_stats,
            perf_stats,
        )

        self._capture_omni_connector_output(model_runner_output)
        OmniSchedulerMixin._attach_duplex_stage_work(self, scheduler_output, engine_core_outputs)

        # Free blocks that were held for transfer (kv_ready and
        # active_kv_transfers updates already done before the per-request loop).
        if kv_extracted_ids:
            for req_id in kv_extracted_ids:
                try:
                    if req_id in self.waiting_for_transfer_free:
                        req = self.requests.get(req_id)
                        if req:
                            self._free_blocks(req)
                            if req_id in self.transfer_triggered_requests:
                                self.transfer_triggered_requests.remove(req_id)
                            self.active_kv_transfers.discard(req_id)
                            self.pending_stop_after_extraction.discard(req_id)
                            logger.debug(f"Freed blocks for {req_id} after transfer extraction")
                        self.waiting_for_transfer_free.remove(req_id)
                except Exception:
                    init_logger(__name__).exception("Failed to free blocks for %s after transfer", req_id)

        return engine_core_outputs

    def _fail_hybrid_checkpoint_session(
        self,
        session: Request,
        exc: Exception,
        *,
        caller_owns_free: bool = False,
        undo_park_count: bool = False,
    ) -> None:
        """Fail only this streaming session on a hybrid checkpoint error instead of crashing EngineCore."""
        req_id = session.request_id
        reason = str(exc)
        logger.error("[Omni] %s: %s; failing streaming session", req_id, reason)
        overflow = getattr(self, "_streaming_context_overflow", None)
        if overflow is None:
            overflow = self._streaming_context_overflow = {}
        overflow[req_id] = (int(getattr(session, "client_index", 0) or 0), reason)
        overflowed = getattr(self, "_overflowed_streaming_requests", None)
        if overflowed is None:
            overflowed = self._overflowed_streaming_requests = set()
        overflowed.add(req_id)
        pending_updates = getattr(session, "streaming_queue", None)
        if pending_updates is not None:
            pending_updates.clear()
        ckpt_coord = getattr(self, "_hybrid_checkpoint_coordinator", None)
        if ckpt_coord is not None:
            ckpt_coord.on_request_preempted_or_finished(session)
        if caller_owns_free:
            if undo_park_count:
                self.num_waiting_for_streaming_input -= 1
            return
        if not RequestStatus.is_finished(session.status):
            self.finish_requests((req_id,), RequestStatus.FINISHED_ERROR)

    def _apply_hybrid_checkpoint_restore(
        self,
        session: Request,
        *,
        restore_tag: Any,
        expected_gen: int | None,
        save_tag: Any | None,
        enc_cursor: int,
        new_prompt_token_ids: list[int] | None,
        new_mm_features: Any | None,
        arrival_time: float | None,
        sampling_params: Any | None,
        perf_chunk: Any | None,
        enqueue: bool | None = None,
        caller_owns_free: bool = False,
        undo_park_count: bool = False,
    ) -> bool:
        """Atomically restore a quiescent session to its saved checkpoint and re-admit it."""
        from vllm_omni.core.sched.hybrid_checkpoint import HybridCheckpointError

        ckpt_coord = self._hybrid_checkpoint_coordinator
        if sampling_params is not None:
            session.sampling_params = sampling_params
            if getattr(sampling_params, "max_tokens", None) is not None:
                session.max_tokens = sampling_params.max_tokens
        try:
            ckpt_coord.prepare_restore(
                session,
                self.kv_cache_manager,
                tag=restore_tag,
                new_prompt_token_ids=new_prompt_token_ids,
                new_mm_features=new_mm_features,
                expected_generation=expected_gen,
            )
        except HybridCheckpointError as exc:
            self._fail_hybrid_checkpoint_session(
                session,
                exc,
                caller_owns_free=caller_owns_free,
                undo_park_count=undo_park_count,
            )
            return False
        if hasattr(session, "block_hashes") and isinstance(session.block_hashes, list):
            hash_bs = int(getattr(self, "hash_block_size", 0) or 0)
            if hash_bs > 0:
                del session.block_hashes[session.num_computed_tokens // hash_bs :]
        if hasattr(session, "update_block_hashes"):
            session.update_block_hashes()
        if save_tag is not None:
            ckpt_coord.arm_save(session.request_id, tag=save_tag, encoder_cursor=enc_cursor)
        if arrival_time is not None:
            session.arrival_time = arrival_time
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        session.status = RequestStatus.WAITING
        self.deferred_waiting.discard(session)
        in_kv_holding = session in self.kv_holding_waiting
        if in_kv_holding:
            self.kv_holding_waiting.remove_requests((session,))
        should_enqueue = in_kv_holding if enqueue is None else enqueue
        if should_enqueue and session not in self.running and session not in self.waiting:
            self._enqueue_waiting_request(session)
        if getattr(self, "queued_workload_tally", None) is not None and hasattr(self, "_refresh_queued_workload"):
            self._refresh_queued_workload(session)
        set_request_perf_chunk(session, perf_chunk)
        return True

    def _update_request_as_session(self, session: Request, update: StreamingUpdate) -> bool:
        """Apply the next streaming update to a persistent session.

        Stage 0 uses upstream prompt extension. A MiniCPM Talker preserves its
        accumulated prompt while it fits, then rebuilds a bounded window and
        re-enters admission. Other downstream stages retain their existing
        replacement or connector-polling behavior.

        Discards the last sampled output token from the prior input chunk at
        stage 0.

        Returns whether the update was applied, per the pinned upstream
        contract: ``_handle_stopped_request`` resumes a session only on a
        truthy result and parks it (``WAITING_FOR_STREAMING_REQ``) otherwise.
        Every replacement path here ends with the session re-entering
        admission, so it reports True; an overflow reports False and is
        finished by ``_handle_stopped_request``'s overflow guard. An update
        upstream's own ``max_model_len`` guard drops also reports False, but
        leaves the session alive (``dropped_streaming_updates``): its
        provisional token state is rolled back and its empty reply is frozen
        at the rejection.
        """
        req_id = session.request_id
        perf_chunk = perf_chunk_from_buffer(getattr(update, "model_intermediate_buffer", None))
        # Kept so an update upstream drops can hand the snapshot back to the
        # turn it interrupted.
        prior_prompt_len_snapshot = self._new_prompt_len_snapshot.get(req_id)
        self._new_prompt_len_snapshot[req_id] = len(update.prompt_token_ids)
        outstanding_async_tokens = getattr(session, "num_output_placeholders", 0)
        # Use the same confirmed span that upstream preserves when extending
        # a session. The segment output list is cleared on a resumable stop,
        # and, for an already queued append, can still include its terminator.
        confirmed_end = session.num_computed_tokens - outstanding_async_tokens
        segment_output_ids = list(session._all_token_ids[session.num_prompt_tokens : confirmed_end])
        completed_terminator = (
            session._all_token_ids[confirmed_end]
            if session.num_prompt_tokens <= confirmed_end < len(session._all_token_ids)
            else None
        )
        # Seed the stale share in SCHEDULED-token units (see the segment-stop
        # site in update_from_output): num_in_flight_tokens matches what each
        # pre-replacement frame will drain, so the counter reaches exactly
        # zero and the new segment's frames are never swallowed. This also
        # covers an in-flight prefill chunk, which carries no placeholders
        # but must still have its late output dropped. Assign, never
        # accumulate: update_from_output fences the same in-flight tokens when
        # a resumable stop applies a queued update through this helper.
        in_flight_tokens = int(getattr(session, "num_in_flight_tokens", 0) or 0)
        if in_flight_tokens > 0:
            session.drop_stale_output = True
            session.num_stale_output_tokens = in_flight_tokens
        if outstanding_async_tokens > 0:
            # Async scheduling may already have sampled the previous
            # segment's next token. Drop that late token instead of
            # appending it to the new streaming segment.
            session.async_tokens_to_discard = 1
            session.num_computed_tokens -= session.num_output_placeholders
            session.num_output_placeholders = 0
            session.num_output_placeholder_steps = 0
        # Clear stale drafts unconditionally, not only under
        # async scheduling. With async off -- which the K-step vehicle
        # requires -- a draft proposed before the segment boundary survived
        # into the next segment's prefill; the runner discards prefill rows
        # that are not the final chunk, so that row produced no token
        # forever and the request either tripped a negative num_new_tokens
        # or livelocked until it timed out.
        session.spec_token_ids = []
        stage_id = self.vllm_config.model_config.stage_id

        update_infos = (
            getattr(update, "model_intermediate_buffer", None),
            getattr(update, "additional_information", None),
        )
        upd_buf = update_infos[0]
        from vllm_omni.core.sched.hybrid_checkpoint import ORDERED_CONTROL_BARRIER_KEY

        is_upd_interruption = bool(isinstance(upd_buf, dict) and upd_buf.get(ORDERED_CONTROL_BARRIER_KEY) is True)
        session._is_interruption_barrier = is_upd_interruption
        if is_upd_interruption:
            queued_barriers = int(getattr(session, "_queued_interruption_barriers", 0) or 0)
            session._queued_interruption_barriers = max(0, queued_barriers - 1)
        # Hybrid (KV + GDN/Mamba) state checkpoint directives on streaming updates.
        ckpt_coord = getattr(self, "_hybrid_checkpoint_coordinator", None)
        pending_save = None
        if ckpt_coord is not None:
            from vllm_omni.core.sched.hybrid_checkpoint import (
                DeferredCheckpointRestore,
                extract_checkpoint_directive,
            )

            for info in update_infos:
                save_tag, restore_tag, expected_gen, enc_cursor, pause_park = extract_checkpoint_directive(info)
                if save_tag is None and restore_tag is None and not pause_park:
                    continue
                update_mm_features = getattr(update, "mm_features", None)
                caller_owns_free = RequestStatus.is_finished(session.status)
                parked_by_update = False
                if pause_park:
                    was_parked = session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
                    quiescent_now = ckpt_coord.request_pause_and_park(session, discard_uncommitted=True)
                    if quiescent_now:
                        if not was_parked:
                            self.num_waiting_for_streaming_input += 1
                            parked_by_update = True
                    elif restore_tag is not None:
                        # Tick 1 of 2-tick protocol: let the <=1 in-flight step drain
                        # in update_from_output() before atomically restoring on Tick 2.
                        ckpt_coord.defer_restore(
                            req_id,
                            DeferredCheckpointRestore(
                                tag=restore_tag,
                                expected_generation=expected_gen,
                                save_tag_after=save_tag,
                                encoder_cursor=enc_cursor,
                                new_prompt_token_ids=list(update.prompt_token_ids),
                                new_mm_features=list(update_mm_features) if update_mm_features else None,
                                arrival_time=update.arrival_time,
                                sampling_params=update.sampling_params,
                                perf_chunk=perf_chunk,
                            ),
                        )
                        return False
                if restore_tag is not None:
                    return self._apply_hybrid_checkpoint_restore(
                        session,
                        restore_tag=restore_tag,
                        expected_gen=expected_gen,
                        save_tag=save_tag,
                        enc_cursor=enc_cursor,
                        new_prompt_token_ids=update.prompt_token_ids,
                        new_mm_features=update_mm_features,
                        arrival_time=update.arrival_time,
                        sampling_params=update.sampling_params,
                        perf_chunk=perf_chunk,
                        caller_owns_free=caller_owns_free,
                        undo_park_count=parked_by_update,
                    )
                if save_tag is not None:
                    pending_save = (save_tag, enc_cursor)
                break
        if self.chunk_transfer_adapter and self.chunk_transfer_adapter.receives_chunks:
            self.chunk_transfer_adapter.requests_num_chunks_sent.pop(session.external_req_id, None)
            if stage_id != 0:
                session._omni_segment_generation = int(getattr(session, "_omni_segment_generation", 0) or 0) + 1
                # Downstream async-chunk stages receive real payloads from the
                # connector. This update only resumes polling for the next segment.
                self.chunk_transfer_adapter.segment_finished_requests.discard(session.request_id)
                # Do not replace prompt/additional_information here; the next
                # upstream chunk will populate them in chunk transfer adapter.
                session.arrival_time = update.arrival_time
                session.sampling_params = update.sampling_params
                if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1
                session.status = RequestStatus.WAITING
                self.deferred_waiting.discard(session)
                if session in self.kv_holding_waiting:
                    self.kv_holding_waiting.remove_requests((session,))
                    self._enqueue_waiting_request(session)

                if self.collect_stats:
                    session.record_event(EngineCoreEventType.QUEUED)
                # The segment is resumed with its polling re-armed.
                set_request_perf_chunk(session, perf_chunk)
                return True
        if self._window_policy is not None:
            replacement_len = self._window_policy.prepare_append(
                self,
                session,
                update,
                segment_output_ids=segment_output_ids,
                completed_terminator=completed_terminator,
            )
            if replacement_len is not None:
                # The rebuilt prompt is bounded by the client's window settings,
                # not by the model, so it needs the same max_model_len check as
                # a plain extension. The policy replaces the whole prompt, so the
                # replacement length is the projection, not the session's current
                # prompt plus an extension.
                if self._streaming_update_overflows(session, update, projected_len=replacement_len):
                    return False
                self._release_replaced_streaming_prompt_cache(session)
                self._replace_streaming_session(session, update)
                set_request_perf_chunk(session, perf_chunk)
                return True
        streaming_prompt_payload = next(
            (
                info
                for info in update_infos
                if isinstance(info, dict)
                and isinstance(info.get("meta"), dict)
                and "next_stage_prompt_len" in info["meta"]
            ),
            None,
        )
        chunk_transfer_adapter = self.chunk_transfer_adapter
        update_streaming_prompt = getattr(
            chunk_transfer_adapter,
            "update_streaming_prompt_for_condition",
            None,
        )
        native_prompt = bool(getattr(self, "_native_data_plane", False))
        if (
            stage_id != 0
            and streaming_prompt_payload is not None
            and (callable(update_streaming_prompt) or native_prompt)
        ):
            mm_feature_base = session.num_computed_tokens
            try:
                if callable(update_streaming_prompt):
                    replaced = update_streaming_prompt(streaming_prompt_payload, session, update_prompt=True)
                else:
                    replaced = self._update_native_streaming_prompt(session, streaming_prompt_payload)
            except ValueError as exc:
                # This streaming update has already been dequeued. Report the
                # permanent contract failure so the next scheduling pass
                # finishes only this request instead of crashing EngineCore.
                if chunk_transfer_adapter is not None:
                    chunk_transfer_adapter.record_receive_failure(req_id, str(exc))
                else:
                    self._streaming_context_overflow[req_id] = (session.client_index, str(exc))
                    if not session.is_finished():
                        self.finish_requests((req_id,), RequestStatus.FINISHED_ERROR)
                # The failure is terminal for the session. Upstream's drain
                # tries the next queued entry after a False verdict, which
                # would resume a request that is about to be failed, so
                # discard the pending turns as a context overflow does.
                # Queue only: the free stays with whichever path above (or
                # the ``_handle_stopped_request`` caller) already owns it.
                pending_updates = getattr(session, "streaming_queue", None)
                if pending_updates is not None:
                    pending_updates.clear()
                # Not applied: the failure is recorded and the request is
                # finished (or failed by the adapter), never resumed.
                return False
            if replaced is not None:
                if replaced:
                    # The window recipe needs the old prompt and confirmed
                    # codec ids, so it runs before their KV/encoder state is
                    # released. The rebuilt prompt is then admitted from zero.
                    self._release_replaced_streaming_prompt_cache(session)
                    self._reset_streaming_session_replacement_state(session)
                else:
                    session._omni_segment_generation = int(getattr(session, "_omni_segment_generation", 0) or 0) + 1
                    if update.mm_features:
                        # Match upstream streaming-session extension semantics.
                        # The helper has already appended this condition, so use
                        # the pre-append confirmed length as the MM offset base.
                        for mm_feature in update.mm_features:
                            mm_feature.mm_position = replace(
                                mm_feature.mm_position,
                                offset=mm_feature.mm_position.offset + mm_feature_base,
                            )
                        session.mm_features.extend(update.mm_features)
                self._finish_streaming_session_update(session, update)
                set_request_perf_chunk(session, perf_chunk)
                return True
        if _streaming_update_replaces_prompt(update_infos):
            self._release_replaced_streaming_prompt_cache(session)
            self._replace_streaming_session(session, update)
            set_request_perf_chunk(session, perf_chunk)
            return True
        if self._streaming_update_overflows(session, update):
            return False
        session._omni_segment_generation = int(getattr(session, "_omni_segment_generation", 0) or 0) + 1
        # The pin truncates at ``num_tokens - 1`` and asserts that
        # ``num_computed_tokens`` does not pass that index. Omni still keeps
        # every computed token: when the computed span already includes the
        # final token, append a sentinel so the truncation drops the copy
        # and the ``hash_block_size`` slice stays in range.
        # Both adjustments are provisional: upstream runs its own
        # ``max_model_len`` guard before it truncates, so a dropped update
        # never consumes them.
        prior_num_computed_tokens = session.num_computed_tokens
        sentinel_appended = False
        if session.num_computed_tokens >= session.num_tokens and session._all_token_ids:
            session._all_token_ids.append(session._all_token_ids[-1])
            sentinel_appended = True
        if session.num_tokens > 0 and session.num_computed_tokens > session.num_tokens - 1:
            session.num_computed_tokens = session.num_tokens - 1
        applied = super()._update_request_as_session(session, update)
        if not applied:
            # Dropped by upstream, session kept alive. Undo the provisional
            # token/computed state so the sentinel does not survive as a
            # phantom output token, and leave the active turn's
            # ``model_intermediate_buffer`` and prompt-length snapshot alone.
            if sentinel_appended:
                session._all_token_ids.pop()
            session.num_computed_tokens = prior_num_computed_tokens
            if prior_prompt_len_snapshot is None:
                self._new_prompt_len_snapshot.pop(req_id, None)
            else:
                self._new_prompt_len_snapshot[req_id] = prior_prompt_len_snapshot
            self._snapshot_dropped_streaming_update_reply(session)
            return False
        if pending_save is not None and ckpt_coord is not None:
            ckpt_coord.arm_save(req_id, tag=pending_save[0], encoder_cursor=pending_save[1])
        if hasattr(update, "model_intermediate_buffer"):
            session.model_intermediate_buffer = update.model_intermediate_buffer
        # Stage 0 extends the prompt through upstream's body; propagate its
        # applied/dropped verdict for the pinned _handle_stopped_request loop.
        set_request_perf_chunk(session, perf_chunk)
        return True

    def _snapshot_dropped_streaming_update_reply(self, session: Request) -> None:
        """Freeze the empty LENGTH reply of an update upstream just dropped.

        The reply is emitted later, from ``update_from_output``. By then a
        following queued update may have been applied to the same session,
        moving its segment generation and recording that update's events.
        Fix the routing metadata now and leave the session's event list to
        the turns that own it (upstream's dropped reply carries no events
        either).
        """
        replies = getattr(self, "_dropped_streaming_update_replies", None)
        if replies is None:
            replies = self._dropped_streaming_update_replies = []
        replies.append(
            (
                session,
                session.client_index,
                OmniEngineCoreOutput(
                    request_id=session.request_id,
                    new_token_ids=[],
                    finish_reason=FinishReason.LENGTH,
                    trace_headers=session.trace_headers,
                    is_segment_finished=True,
                    segment_generation=_segment_generation_of(session),
                ),
            )
        )

    def _update_native_streaming_prompt(self, session: Request, payload: dict[str, Any]) -> bool | None:
        """Delegate streaming prompt policy to the stage's payload processor."""
        if not hasattr(self, "_native_prompt_hook"):
            path = getattr(self.vllm_config.model_config, "custom_process_next_stage_input_func", None)
            processor = resolve_obj_by_qualname(path) if path else None
            self._native_prompt_hook = getattr(processor, "update_streaming_prompt_for_condition", None)
        if self._native_prompt_hook is None:
            return None
        return self._native_prompt_hook(self.vllm_config.model_config, session, payload)

    # Prefix of the stop_reason carried by the FinishReason.ERROR output, so the
    # serving side can map it to a stable error code.
    STREAMING_CONTEXT_OVERFLOW_STOP_REASON = CONTEXT_LENGTH_EXCEEDED

    def _streaming_update_overflows(
        self,
        session: Request,
        update: StreamingUpdate,
        *,
        projected_len: int | None = None,
    ) -> bool:
        """Check whether a streaming update leaves room for the next sampled token.

        Reject overflow before mutating the prompt. A prompt exactly at the
        model limit also overflows because each append needs a listen/speak
        token. Finish through the normal request lifecycle."""
        max_model_len = getattr(self, "max_model_len", None)
        if max_model_len is None:
            model_config = getattr(getattr(self, "vllm_config", None), "model_config", None)
            max_model_len = getattr(model_config, "max_model_len", None)
        if not max_model_len:
            return False
        new_tokens = len(update.prompt_token_ids or ())
        # The extended prompt is the current prompt plus the computed output
        # tokens upstream keeps, then the update: num_computed_tokens covers
        # both when the prompt was fully computed. A caller that already knows
        # the post-update prompt length (a window rebuild) passes it instead.
        projected = (
            max(int(session.num_prompt_tokens), int(session.num_computed_tokens)) + new_tokens
            if projected_len is None
            else int(projected_len)
        )
        # Room for the tokens one step samples on top of the prompt (1 without
        # speculative decoding). __new__-built test schedulers carry no
        # num_sampled_tokens_per_step.
        if projected + self._streaming_sample_room() <= int(max_model_len):
            return False
        self._record_context_overflow(session, projected, int(max_model_len))
        if session.is_finished():
            # Reached from ``_handle_stopped_request`` with a queued update.
            # ``update_from_output`` frees every request that call reports as
            # finished, so finishing the session here too would free it twice.
            # ``_handle_stopped_request`` below takes it out of admission and
            # leaves the single free to the caller.
            return True
        self.finish_requests((session.request_id,), RequestStatus.FINISHED_ERROR)
        return True

    def _streaming_sample_room(self) -> int:
        return max(1, int(getattr(self, "num_sampled_tokens_per_step", 1) or 1))

    def _record_context_overflow(self, session: Request, projected: int, max_model_len: int) -> None:
        reason = (
            f"{self.STREAMING_CONTEXT_OVERFLOW_STOP_REASON}: streaming session prompt would grow to "
            f"{projected} tokens, leaving no room to sample within max_model_len {int(max_model_len)}"
        )
        logger.error(
            "[Omni] %s: %s; rejecting the streaming prompt",
            session.request_id,
            reason,
        )
        overflow = getattr(self, "_streaming_context_overflow", None)
        if overflow is None:
            overflow = self._streaming_context_overflow = {}
        overflow[session.request_id] = (int(getattr(session, "client_index", 0) or 0), reason)
        overflowed = getattr(self, "_overflowed_streaming_requests", None)
        if overflowed is None:
            overflowed = self._overflowed_streaming_requests = set()
        overflowed.add(session.request_id)
        # The upstream drain tries subsequent entries after a rejected update.
        # An Omni context overflow ends the session, discarding pending turns.
        if session.streaming_queue is not None:
            session.streaming_queue.clear()

    def _minicpmo45_terminal_rows_enabled(self) -> bool:
        """Ordinary-turn MiniCPM-o Thinker on MRv2 with a full-payload handoff."""
        cache = getattr(self, "_minicpmo45_terminal_rows_cache", None)
        if cache is None:
            model = getattr(getattr(self, "vllm_config", None), "model_config", None)
            cache = self._minicpmo45_terminal_rows_cache = bool(
                getattr(model, "model_arch", None) == "MiniCPMO45OmniForConditionalGeneration"
                and getattr(model, "model_stage", None) == "llm"
                and getattr(model, "session_mode", "turn") == "turn"
                and not getattr(model, "async_chunk", False)
            )
        return cache

    def _minicpmo45_feeds_talker(self, request: Request) -> bool:
        """Whether a later stage takes this request's rows.

        A request that ends at stage 0 (``modalities=["text"]``) has no Talker,
        unless it returns its stage payload for one.
        """
        from vllm_omni.data_entry_keys import returns_stage_payload

        ends_at_stage_zero, _ = self._omni_final_stage_flags(request)
        return not ends_at_stage_zero or returns_stage_payload(getattr(request, "additional_information", None))

    def _minicpmo45_output_cache_trims(self) -> bool:
        """Whether the stage-0 output prefix cache drops rows it counts as delivered.

        The worker runs it only with enable_prefix_caching (the same CacheConfig
        field as enable_caching) and the model's caches_turn_outputs opt-in
        (stage_prefix_cache_config, worker_v2/prefix_cache.py). Its delivery
        watermark advances when a step is scheduled, so it also counts rows of
        an output the scheduler drops.
        """
        from vllm_omni.model_executor.models.minicpmo_4_5.handoff import caches_turn_outputs

        return bool(getattr(getattr(self, "kv_cache_manager", None), "enable_caching", False)) and caches_turn_outputs(
            getattr(self, "vllm_config", None)
        )

    def _hold_minicpmo45_terminal_steps(self) -> list[tuple[Request, int]]:
        """Keep terminal forwards draft-free and never schedule one twice.

        A step may not start while the in-flight step can still end the reply
        at its length limit: its input would be the final token with drafts.
        Returns the held requests with their previous eligible step.
        """
        if not self._minicpmo45_terminal_rows_enabled():
            return []
        held = []
        for request in self.running:
            pending = request.request_id in self._minicpmo45_terminal_rows
            if pending:
                request.spec_token_ids = []
            in_flight = request.num_output_placeholders > 0
            if in_flight and (
                pending
                or (
                    request.num_output_tokens + request.num_output_placeholders >= request.max_tokens
                    and self._minicpmo45_feeds_talker(request)
                )
            ):
                held.append((request, request.next_decode_eligible_step))
                request.next_decode_eligible_step = _HELD_DECODE_STEP
        return held

    def _trim_minicpmo45_terminal_drafts(self, scheduler_output: SchedulerOutput) -> None:
        """Book a pending terminal forward without drafts, before upstream books the step.

        The holds above only see ``self.running``. A readmission whose prefix hit
        reaches the final token is padded with draft slots by upstream admission.
        """
        terminal_rows = getattr(self, "_minicpmo45_terminal_rows", None)
        if not terminal_rows:
            return
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        trimmed = [r for r in spec_tokens if r in terminal_rows]
        for req_id in trimmed:
            scheduler_output.num_scheduled_tokens[req_id] -= len(spec_tokens.pop(req_id))
        if trimmed:
            scheduler_output.total_num_scheduled_tokens = sum(scheduler_output.num_scheduled_tokens.values())

    def _release_minicpmo45_terminal_holds(self, held: list[tuple[Request, int]]) -> None:
        """Undo the holds, keeping any value schedule() wrote for a held request."""
        for request, eligible_step in held:
            if request.next_decode_eligible_step == _HELD_DECODE_STEP:
                request.next_decode_eligible_step = eligible_step

    def _defer_minicpmo45_terminal_row(
        self, request: Request, preempted: bool = False, final_was_input: bool = False
    ) -> bool:
        """Hold a length stop until its final token is a target input.

        Returns whether the request stops now. A final token that already was
        an input, or that the context limit leaves no position for, stops as
        before. A preempted request whose stale output committed the final
        token waits for its recompute, whose last chunk supplies the row.
        """
        if not (
            request.status == RequestStatus.FINISHED_LENGTH_CAPPED
            and self._minicpmo45_terminal_rows_enabled()
            and not getattr(request, "resumable", False)
            and self._minicpmo45_feeds_talker(request)
        ):
            return True
        missing = request.num_tokens - request.num_computed_tokens
        # vLLM 0.33 rolls num_computed_tokens back past a stop trim, so an
        # accepted draft that ends the reply no longer shows as computed.
        if missing <= 0 or final_was_input:
            return True
        # schedule() can admit one draft-free input only below this bound.
        if request.num_tokens > self.max_model_len - self.num_sampled_tokens_per_step:
            logger.warning_once("MiniCPM-o replies that stop at max_model_len get no Talker row for their final token")
            logger.debug("MiniCPM-o request %s stopped at max_model_len without a final Talker row", request.request_id)
            return True
        if preempted and request.num_computed_tokens == 0:
            # schedule() readmits it only after its stale output drained.
            self._minicpmo45_terminal_rows[request.request_id] = _MiniCPMO45TerminalRow(
                request.status, request.stop_reason, request.num_tokens - 1, request.output_token_ids[-1]
            )
            request.status = RequestStatus.PREEMPTED
            return False
        if missing != 1 or request.num_output_placeholders or request.num_in_flight_tokens:
            logger.warning("MiniCPM-o request %s cannot take a draft-free terminal forward", request.request_id)
            request.status = RequestStatus.FINISHED_ERROR
            request.stop_reason = "MiniCPM-o terminal own row cannot be materialized"
            return True
        self._minicpmo45_terminal_rows[request.request_id] = _MiniCPMO45TerminalRow(
            request.status, request.stop_reason, request.num_tokens - 1, request.output_token_ids[-1]
        )
        request.status = RequestStatus.RUNNING
        request.spec_token_ids = []
        return False

    def _finish_minicpmo45_terminal_row(
        self, request: Request, terminal: _MiniCPMO45TerminalRow, payload: object
    ) -> bool:
        """Restore the length stop once the final own row was returned."""
        from vllm_omni.model_executor.models.minicpmo_4_5.handoff import ends_with_own_row, has_no_rows

        if not request.is_finished() and (
            request.num_computed_tokens < request.num_tokens or request.num_in_flight_tokens > 0
        ):
            # A recompute has not returned the final token. Outputs arrive in
            # schedule order and _hold_minicpmo45_terminal_steps books nothing
            # after the step that reaches it, so that step's output comes last.
            return False
        self._minicpmo45_terminal_rows.pop(request.request_id, None)
        if request.is_finished():
            return True
        # The stage-0 output prefix cache drops rows it already delivered from a
        # recompute, so a recompute after the emitted own row is empty.
        trimmed_after_emit = (
            terminal.row_emitted
            and request.num_preemptions > 0
            and self._minicpmo45_output_cache_trims()
            and has_no_rows(payload)
        )
        if request.num_computed_tokens == request.num_tokens and (
            ends_with_own_row(payload, terminal.position, terminal.token_id) or trimmed_after_emit
        ):
            request.status, request.stop_reason = terminal.status, terminal.stop_reason
        else:
            logger.warning("MiniCPM-o request %s: terminal forward lacks the final own row", request.request_id)
            request.status = RequestStatus.FINISHED_ERROR
            request.stop_reason = "MiniCPM-o terminal forward did not return the final token's own row"
        return True

    @staticmethod
    def _note_minicpmo45_emitted_own_row(terminal: _MiniCPMO45TerminalRow, emitted: object) -> None:
        """Record that an emitted output of a pending stop ended at its final own row."""
        from vllm_omni.model_executor.models.minicpmo_4_5.handoff import ends_with_own_row

        if ends_with_own_row(emitted, terminal.position, terminal.token_id):
            terminal.row_emitted = True

    def _is_duplex_stage0(self) -> bool:
        """Whether this scheduler is stage 0 of a duplex deployment."""
        config = getattr(getattr(self, "vllm_config", None), "model_config", None)
        if getattr(config, "session_mode", "turn") != "duplex":
            return False
        return getattr(config, "stage_id", 0) == 0

    def _duplex_stage0_parked_headroom(self) -> int:
        """Parked duplex stage-0 sessions to leave out of this step's admission count.

        Upstream adds ``num_waiting_for_streaming_input`` to ``len(running)``
        before comparing with ``max_num_active_reqs``, because a parked request
        keeps its model-runner row. On duplex stage 0 a park lists the request in
        ``reset_preempted_req_ids`` instead: the runner frees the row before its
        next add while the scheduler keeps the KV blocks, and the session's next
        input re-adds it through ``scheduled_new_reqs``. Applied once to the
        base active-request cap inside ``_begin_seeded_isolation`` before the
        seeded-solo ``min(...)`` so parked sessions are never counted twice.
        """
        if not self._is_duplex_stage0():
            return 0
        return int(getattr(self, "num_waiting_for_streaming_input", 0) or 0)

    def _handle_stopped_request(self, request: Request) -> bool:
        """Keep terminal sessions out of admission after context overflow."""
        overflow = getattr(self, "_streaming_context_overflow", None)
        if overflow and request.request_id in overflow:
            self._finish_overflowed_streaming_session(request)
            return True
        if self._resume_native_chunk_receiver(request):
            return False
        finished = super()._handle_stopped_request(request)
        overflow = getattr(self, "_streaming_context_overflow", None)
        if overflow and request.request_id in overflow:
            self._finish_overflowed_streaming_session(request)
            return True
        if not finished:
            if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ and self._is_duplex_stage0():
                self.reset_preempted_req_ids.add(request.request_id)
            if request not in self.waiting:
                # This path admits resumed sessions because Omni overrides the
                # upstream update_from_output path that normally does so.
                self._enqueue_waiting_request(request)
        return finished

    def _finish_overflowed_streaming_session(self, request: Request) -> None:
        """Take a terminal session back out of admission.

        Queues and status only. ``update_from_output`` frees every request
        ``_handle_stopped_request`` reports as finished, so freeing here as
        well deletes it from ``self.requests`` twice (``KeyError`` in
        ``_free_blocks``) and skips the caller's input-coordinator cleanup.
        """
        self.waiting.remove_requests((request,))
        self.kv_holding_waiting.remove_requests((request,))
        self.deferred_waiting.discard(request)
        if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        request.status = RequestStatus.FINISHED_ERROR
        request.resumable = False

    def _emit_streaming_context_overflow_outputs(self, outputs: dict[int, list[EngineCoreOutput]]) -> None:
        """Turn recorded context overflows into explicit error outputs.

        Without this the finished session would only get the synthesized
        ``FinishReason.ABORT`` output, which a client cannot tell apart from
        its own cancel.
        """
        overflow = getattr(self, "_streaming_context_overflow", None)
        if not overflow:
            return
        for request_id, (client_index, reason) in list(overflow.items()):
            outputs.setdefault(client_index, []).append(
                OmniEngineCoreOutput(
                    request_id=request_id,
                    new_token_ids=[],
                    finish_reason=FinishReason.ERROR,
                    stop_reason=reason,
                )
            )
        overflow.clear()

    def _emit_dropped_streaming_update_outputs(self, outputs: dict[int, list[EngineCoreOutput]]) -> set[int]:
        """Emit frozen empty replies and keep them out of token coalescing."""
        reply_ids: set[int] = set()
        replies = getattr(self, "_dropped_streaming_update_replies", None)
        if replies:
            for request, client_index, reply in replies:
                if not request.is_finished():
                    outputs.setdefault(client_index, []).append(reply)
                    reply_ids.add(id(reply))
            replies.clear()

        # The upstream queue owns scheduler liveness until all replies drain.
        dropped = getattr(self, "dropped_streaming_updates", None)
        if dropped:
            dropped.clear()
        return reply_ids

    def _scheduler_reserved_blocks(self, request: Request) -> int:
        """Per-request term of vLLM's ``_inflight_prefill_reserved_blocks`` (the async-load ``reserved_blocks``).

        Must match it: a parked async KV load's cached reservation, or the blocks an
        in-flight prefill still needs, both including speculative-decode slots.
        """
        parked = self._parked_reservations.get(request)
        if parked is not None:
            return parked
        return self._request_remaining_blocks(request) if request in self._inflight_prefills else 0

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        # TODO(wzliu)! for offline mode, we should not end process until all data is transferred
        """Mark a request as finished and free its resources."""
        assert request.is_finished()
        _ensure_pd_transfer_state(self)
        self._record_full_payload_discard(request)

        terminal_rows = getattr(self, "_minicpmo45_terminal_rows", None)
        if terminal_rows:
            terminal_rows.pop(request.request_id, None)

        streams = getattr(self, "_model_input_streams", None)
        if streams is not None:
            streams.pop(request.request_id, None)
        if self._preemption_reserve is not None:
            self._preemption_reserve.on_free(request)
        if getattr(self, "_parked_reservations", None):
            self._unreserve_parked(request)
        if getattr(self, "_kv_fetch_stages", None):
            self._set_kv_fetch_stage(request, None)

        # [Upstream compat] Discard request from in-flight prefills set added
        # upstream for routed-experts in-flight reservation tracking.
        # Use getattr for safety with test __new__ code paths.
        getattr(self, "_inflight_prefills", set()).discard(request)

        # 1. Standard cleanup parts from base _free_request
        status = getattr(request, "status", None)
        transfer_params = getattr(request, "kv_transfer_params", None)
        native_transfer = (
            transfer_params
            and transfer_params.get("do_remote_decode")
            and getattr(getattr(self.vllm_config, "kv_transfer_config", None), "kv_connector", None)
            == "MooncakeConnector"
        )
        if native_transfer and status == RequestStatus.FINISHED_STOPPED:
            request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        num_computed_tokens = None
        if native_transfer:
            # vLLM clips the block table with
            # get_block_ids_for_computed_tokens(). Exclude Omni's optimistic
            # async output placeholders from the physical transfer boundary.
            num_computed_tokens = request.num_computed_tokens
            request.num_computed_tokens = self._get_confirmed_num_computed_tokens(request)
        try:
            connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
        finally:
            if num_computed_tokens is not None:
                request.num_computed_tokens = num_computed_tokens
            if status is not None:
                request.status = status
        if native_transfer and connector_delay_free_blocks:
            assert transfer_params is not None
            kv_xfer_params = {
                **(kv_xfer_params or {}),
                "transfer_id": transfer_params["transfer_id"],
                "num_transfer_tokens": self._get_confirmed_num_computed_tokens(request),
            }

        # EC Connector: mirror the KV hook (upstream v0.28 _free_request).
        # The contract requires firing before the encoder cache is freed so
        # the connector can inspect per-request state (e.g. which mm_hashes
        # it recorded during save_caches()) and emit ec_transfer_params for
        # the response body. getattr: __new__-constructed test schedulers
        # carry no ec_connector attribute.
        ec_xfer_params: dict[str, Any] | None = None
        if getattr(self, "ec_connector", None) is not None:
            ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
            connector_delay_free_blocks |= ec_delay_free

        self.encoder_cache_manager.free(request)
        request_id = request.request_id
        self.finished_req_ids.add(request_id)

        if self._dtps is not None:
            is_ar_only = self._dtps.request_is_ar_only(request)
            self._dtps.evict_request(request_id)
            if (
                not is_ar_only
                and status != RequestStatus.FINISHED_ABORTED
                and status != RequestStatus.FINISHED_ERROR
                and status != RequestStatus.FINISHED_IGNORED
            ):
                self._dtps.register_finished_downstream(request_id)

        self._new_prompt_len_snapshot.pop(request_id, None)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)
        elif status == RequestStatus.FINISHED_ABORTED:
            # Without finished-request notifications no synthetic abort output
            # will flush these tokens; the cancelled consumer no longer needs them.
            getattr(self, "_held_token_ids", {}).pop(request_id, None)

        # Mirror the generation scheduler's try/finally pattern so the
        # input_coordinator entry is always pruned along every return path,
        # including the early returns for in-flight / waiting KV transfers
        # below. _free_input_coordinator_request is a no-op when the
        # coordinator is None, so the unconditional finally is safe.
        try:
            # 2. Omni Specific: Check if we need to transfer KV
            if getattr(request, "status", None) in _NON_TRANSFERABLE_FINISH_STATUSES:
                # A failed request must never create a new downstream KV
                # payload. Drop work that has not reached the runner yet. If
                # extraction is already active, keep the blocks alive until
                # its acknowledgement arrives; freeing them here would race
                # the worker reading those blocks.
                self.requests_needing_kv_transfer.pop(request_id, None)
                self.pending_stop_after_extraction.discard(request_id)
                if request_id in self.active_kv_transfers:
                    self.waiting_for_transfer_free.add(request_id)
                    delay_free_blocks = True
                else:
                    self.waiting_for_transfer_free.discard(request_id)
                    self.transfer_triggered_requests.discard(request_id)
                logger.debug(
                    "Skipping downstream KV transfer for request %s with status %s",
                    request_id,
                    request.status.name,
                )
            elif self._should_transfer_kv_for_request(request_id):
                already_triggered = request_id in self.transfer_triggered_requests
                is_active = request_id in self.active_kv_transfers

                if already_triggered:
                    if is_active:
                        # It triggered but hasn't finished yet. We MUST wait.
                        logger.debug(f"[Omni] Request {request_id} finished but transfer is still ACTIVE. Waiting.")
                        self.waiting_for_transfer_free.add(request_id)
                        self._kv_wait_start_ts[request_id] = time.monotonic()
                        kv_xfer_params = None
                        return kv_xfer_params, ec_xfer_params
                    elif request_id in self.waiting_for_transfer_free:
                        # Blocks held until KV extraction completes in a future step.
                        return None, ec_xfer_params
                    else:
                        logger.debug(
                            f"[Omni] Request {request_id} finished and transfer no longer ACTIVE (extracted/acked). "
                            "Freeing immediately."
                        )
                else:
                    self.waiting_for_transfer_free.add(request_id)
                    self._kv_wait_start_ts[request_id] = time.monotonic()
                    confirmed_computed = self._get_confirmed_num_computed_tokens(request)
                    if getattr(request, "_pd_terminal_y1", False):
                        # y1 was already terminal; ignore the extra receive-only
                        # forward token so D forwards exactly P's prompt KV.
                        confirmed_computed = request.pd_continuation.prompt_len
                    self._mark_request_for_kv_transfer(request_id, confirmed_computed)
                    # Return KV transfer metadata so it propagates to RequestOutput
                    if request_id in self.requests_needing_kv_transfer:
                        transfer_data = self.requests_needing_kv_transfer[request_id]
                        kv_xfer_params = {
                            "past_key_values": transfer_data["block_ids"],
                            "kv_metadata": {
                                "seq_len": transfer_data["seq_len"],
                                "block_ids": transfer_data["block_ids"],
                            },
                        }
                        # Also update request.additional_information for good measure
                        add_info = getattr(request, "additional_information", None)
                        # If additional_information is an AdditionalInformationPayload-like object,
                        # unpack it into a plain dict.
                        if (
                            add_info is not None
                            and hasattr(add_info, "entries")
                            and isinstance(getattr(add_info, "entries"), dict)
                        ):
                            request.additional_information = deserialize_additional_information(add_info)
                            add_info = request.additional_information
                        if add_info is None:
                            request.additional_information = {}
                            add_info = request.additional_information
                        if isinstance(add_info, dict):
                            add_info.update(kv_xfer_params)

                    return kv_xfer_params, ec_xfer_params

            # 3. Standard Freeing
            if connector_delay_free_blocks:
                # Upstream _free_request: blocks held for a connector send keep
                # workers polling for the finished transfer; _free_blocks
                # discards the id once the blocks are released.
                self._kv_transfer_req_ids.add(request_id)
            delay_free_blocks |= connector_delay_free_blocks
            if not delay_free_blocks:
                self._free_blocks(request)

            return kv_xfer_params, ec_xfer_params
        finally:
            # Pop last: _should_transfer_kv_for_request() above reads the
            # flags through _omni_final_stage_flags(), which re-caches them.
            self._omits_kv_transfer_cache.pop(request_id, None)
            self._free_input_coordinator_request(request_id)
            # Normal completion runs through here, not finish_requests()
            # (the abort path) -- see vllm-project/vllm-omni#5349.
            if self.chunk_transfer_adapter is not None:
                self.chunk_transfer_adapter.cleanup_receiver(request_id)

    def _mark_request_for_kv_transfer(self, req_id: str, seq_len: int) -> None:
        """Mark a request as needing KV cache transfer when it finishes."""
        # Avoid duplicate marking (if already pending in queue)
        if req_id in self.requests_needing_kv_transfer:
            return

        if self._should_transfer_kv_for_request(req_id):
            # [Omni] Get block IDs from KVCacheManager
            try:
                block_ids_tuple = self.kv_cache_manager.get_block_ids(req_id)
                if block_ids_tuple and len(block_ids_tuple) > 0:
                    block_ids = block_ids_tuple[0]

                    # [Omni] Fix: Truncate blocks to match seq_len snapshot
                    # We need to know block_size. Usually in self.cache_config.block_size
                    # Note: vllm_config might not be directly available, check scheduler_config or cache_config
                    if hasattr(self, "cache_config") and hasattr(self.cache_config, "block_size"):
                        block_size = self.cache_config.block_size
                    elif hasattr(self, "scheduler_config") and hasattr(
                        self.scheduler_config, "block_size"
                    ):  # Some versions
                        block_size = self.scheduler_config.block_size
                    else:
                        raise ValueError("Block size not found in cache_config or scheduler_config")

                    # ceil(seq_len / block_size)
                    num_blocks = (seq_len + block_size - 1) // block_size
                    if len(block_ids) > num_blocks:
                        logger.debug(
                            f"[Omni] Truncating blocks for {req_id} from {len(block_ids)} "
                            f"to {num_blocks} (seq_len={seq_len})"
                        )
                        block_ids = block_ids[:num_blocks]

                else:
                    block_ids = []
            except Exception as e:
                init_logger(__name__).warning(f"Failed to get block IDs for {req_id}: {e}")
                block_ids = []

            self.requests_needing_kv_transfer[req_id] = {"seq_len": seq_len, "block_ids": block_ids}
            logger.debug(f"Marked request {req_id} for KV cache transfer (len={seq_len}, blocks={len(block_ids)})")

    def _should_transfer_kv_for_request(self, req_id: str) -> bool:
        """Determine if a request should trigger KV cache transfer."""
        if not self._get_omni_kv_config_value("need_send_cache", False):
            return False
        request = self.requests.get(req_id)
        if request is not None and self._request_omits_kv_transfer_to_next_stage(request):
            return False
        return True

    def _cleanup_kv_tracking(self, request_ids: Iterable[str]) -> None:
        for req_id in request_ids:
            if req_id in self.waiting_for_transfer_free:
                continue
            self.transfer_triggered_requests.discard(req_id)
            self.active_kv_transfers.discard(req_id)
            self.pending_stop_after_extraction.discard(req_id)

    def _has_pending_kv_work(self) -> bool:
        return bool(self.requests_needing_kv_transfer or self.active_kv_transfers or self.waiting_for_transfer_free)

    def has_requests(self) -> bool:
        """Check if there are any requests to process, including KV transfers."""
        return self._has_pending_kv_work() or super().has_requests()

    def has_finished_requests(self) -> bool:
        """Check if there are any finished requests (including those needing KV transfer)."""
        return (
            bool(getattr(self, "_streaming_context_overflow", None))
            or self._has_pending_kv_work()
            or super().has_finished_requests()
        )

    def has_unfinished_requests(self) -> bool:
        """Check if there are any unfinished requests (including those needing KV transfer)."""
        return self._has_pending_kv_work() or super().has_unfinished_requests()

    def get_finished_requests_needing_kv_transfer(self) -> dict[str, dict]:
        """Get and clear the list of requests needing KV cache transfer.
        Returns dict: {req_id: {"seq_len": int, "block_ids": list[int]}}
        """
        requests = self.requests_needing_kv_transfer.copy()

        # Mark these requests as ACTIVE (sent to runner)
        self.active_kv_transfers.update(requests.keys())

        self.requests_needing_kv_transfer.clear()
        return requests


class OmniARAsyncScheduler(OmniARScheduler, AsyncVLLMScheduler):
    """Asynchronous AutoRegressive scheduler."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Fail at startup, not mid-traffic: an armed K-step stage under async
        # scheduling dies inside the first request (see the module note below).
        _reject_kstep_async_scheduling(self)


# K-step multi-frame decode requires async_scheduling off: the booking it relies
# on is written by the synchronous runner contract (the step that reserves
# 1 + num_spec positions and the drafts that fill them are decided together).
# Under async scheduling the scheduler books the spec span one step ahead, and
# the multi-frame loop refuses the resulting steps (mixed spans, and the
# booked positions outrunning the prompt). Measured: stage-1 dies inside a
# request with "multi-frame Talker decode not engaged: request token spans are
# not uniform" (and, before that, "prefill span exceeds condition"), which
# fails every in-flight request. So the K-step overlay keeps
# async_scheduling: false and does not carry async-specific code paths.


def _reject_kstep_async_scheduling(scheduler: OmniARScheduler) -> None:
    """Refuse an async scheduler that drives the K-step multi-frame decode.

    Review follow-up (PR #9733): the combination was known-broken (the note
    below) but only failed once traffic arrived, inside a request. Raise at
    scheduler construction instead, pointing at the two ways out.
    """
    if scheduler._talker_kstep_armed():
        raise ValueError(
            "K-step multi-frame decode requires async_scheduling: false. "
            "Async scheduling books the speculative span one step ahead, "
            "which the multi-frame loop refuses (mixed spans, booked "
            "positions outrunning the prompt). Disable async_scheduling or "
            "remove the Talker speculative config."
        )
