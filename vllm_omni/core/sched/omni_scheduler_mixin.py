# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import math
import os
import queue
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import RequestQueue
from vllm.v1.core.sched.utils import remove_all
from vllm.v1.engine import (
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
)
from vllm.v1.metrics.perf import PerfStats
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.spec_decode.metrics import SpecDecodingStats

from vllm_omni.core.sched.duplex_stage_work import DuplexStageWorkRecorder
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    OmniSchedulingCoordinator,
    uses_full_payload_input_coordinator,
    uses_native_mrv2_data_plane,
    uses_native_resumable_speech,
)
from vllm_omni.core.sched.output import (
    OmniChunkCommit,
    OmniChunkRecvHandle,
    OmniNewRequestData,
    OmniRequestPrewarm,
    OmniSchedulerOutput,
)
from vllm_omni.data_entry_keys import (
    ASYNC_CHUNK_PREWARM_NS,
    JOYAI_FINISH_ON_NEXT_STOP_KEY,
    deserialize_payload,
    request_flag_is_set,
    returns_stage_payload,
    unflatten_payload,
)
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import (
    OmniChunkTransferAdapter,
)
from vllm_omni.distributed.omni_connectors.utils.config import stage_receives_chunks
from vllm_omni.engine import AdditionalInformationPayload, OmniEngineCoreOutput
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.models.minicpmo_4_5.talker_kstep_contract import talker_kstep_frames
from vllm_omni.outputs import OmniConnectorOutput, SchedulingMetadataUpdate

logger = init_logger(__name__)

_STATS_INTERVAL_S = 1.0
_ASYNC_CHUNK_PREWARM_PREFIX = f"{ASYNC_CHUNK_PREWARM_NS}."
_FINISH_ON_NEXT_STOP_ATTR = f"_{JOYAI_FINISH_ON_NEXT_STOP_KEY}"


def _request_finishes_on_next_stop(request: Request) -> bool:
    return request_flag_is_set(request, JOYAI_FINISH_ON_NEXT_STOP_KEY)


def _initialize_resumable_segment_generation(request: Request) -> None:
    """Publish generation 0 on a fresh resumable request before its first park.

    Streaming replacements increment with ``int(getattr(..., 0) or 0) + 1``.
    A missing counter made the first 2150 publish ``None``, so sentence-TTS
    compared ``None`` to ``1`` with the 200 ms token-identity fallback.
    One-shot requests stay unset so connector watermarking does not
    speculate ``generation + 1`` (#6816).
    """
    if not getattr(request, "resumable", False):
        return
    if getattr(request, "_omni_segment_generation", None) is not None:
        return
    request._omni_segment_generation = 0


# Upper bound on how long a request may wait for stage input before the
# scheduler force-fails it.  Defends against stuck consumer-side requests when
# the producer drops a payload, send fails, or recv never arrives.  Override
# per-deployment via VLLM_OMNI_INPUT_WAIT_TIMEOUT_S; set exactly 0 to disable
# the safety net. Negative and non-finite values are rejected at startup.
#
# Scope: both transports.  The full-payload path measures time parked in
# WAITING_FOR_INPUT (``OmniSchedulingCoordinator._waiting_since``); the
# async-chunk path measures time stalled in WAITING_FOR_CHUNK
# (``OmniChunkTransferAdapter._waiting_since``, reset on each chunk arrival).
# One knob, because the question it answers -- "how long may a request wait for
# stage input?" -- does not depend on which transport carries it.
_INPUT_WAIT_TIMEOUT_DEFAULT = 600.0
_INPUT_WAIT_TIMEOUT_RAW = os.environ.get("VLLM_OMNI_INPUT_WAIT_TIMEOUT_S", "600")
try:
    DEFAULT_INPUT_WAIT_TIMEOUT_S: float = float(_INPUT_WAIT_TIMEOUT_RAW)
except ValueError:
    logger.warning(
        "Invalid VLLM_OMNI_INPUT_WAIT_TIMEOUT_S=%r; falling back to %s seconds.",
        _INPUT_WAIT_TIMEOUT_RAW,
        _INPUT_WAIT_TIMEOUT_DEFAULT,
    )
    DEFAULT_INPUT_WAIT_TIMEOUT_S = _INPUT_WAIT_TIMEOUT_DEFAULT

if not math.isfinite(DEFAULT_INPUT_WAIT_TIMEOUT_S):
    # nan compares false against everything, so every deadline check silently
    # passes; inf makes the deadline unreachable. Both disable the net while
    # looking like a number, which is the failure this item exists to stop.
    raise ValueError(
        f"VLLM_OMNI_INPUT_WAIT_TIMEOUT_S={_INPUT_WAIT_TIMEOUT_RAW!r} is not finite. "
        "Use a positive number of seconds, or exactly 0 to disable the deadline."
    )
if DEFAULT_INPUT_WAIT_TIMEOUT_S < 0:
    # Fail at startup rather than substituting a default. `-1` is a common idiom
    # for "no limit", so silently turning it into 600 would give an operator who
    # meant "never time out" mysterious failures ten minutes in.
    raise ValueError(
        f"VLLM_OMNI_INPUT_WAIT_TIMEOUT_S={_INPUT_WAIT_TIMEOUT_RAW!r} is negative. "
        "Use a positive number of seconds, or exactly 0 to disable the deadline."
    )
elif DEFAULT_INPUT_WAIT_TIMEOUT_S == 0:
    # Zero stays a supported opt-out, but it is no longer silent: it disables
    # the deadline on BOTH transports, so a request whose stage input never
    # arrives waits forever. Say which nets just went away.
    logger.warning(
        "VLLM_OMNI_INPUT_WAIT_TIMEOUT_S=0: stage-input deadlines are DISABLED for "
        "both the full-payload path (WAITING_FOR_INPUT) and the async-chunk path "
        "(WAITING_FOR_CHUNK). A request whose input never arrives will wait "
        "indefinitely instead of failing."
    )


if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler as _SchedulerMixinBase
else:
    _SchedulerMixinBase = object


class _OmniWaitingQueue:
    """Let one input-gating pass visit both upstream waiting queues.

    Requests holding KV blocks retain upstream admission priority when input
    gates park, restore or requeue them. Connector state is consumed once per
    scheduler tick, including when both physical queues contain requests.
    """

    def __init__(self, scheduler: Any) -> None:
        self.scheduler = scheduler

    def __iter__(self) -> Iterator[Request]:
        for request_queue in (self.scheduler.kv_holding_waiting, self.scheduler.waiting):
            for request in request_queue:
                # Upstream owns grammar, remote-KV and streaming-update waits.
                # Omni input readiness must not overwrite those statuses.
                if not self.scheduler._is_blocked_waiting_status(request.status):
                    yield request

    def add_request(self, request: Request) -> None:
        self.scheduler._enqueue_waiting_request(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        holding: list[Request] = []
        fresh: list[Request] = []
        for request in requests:
            if self.scheduler._is_blocked_waiting_status(request.status):
                self.scheduler.deferred_waiting.add(request)
            (holding if self.scheduler._holds_kv_blocks(request) else fresh).append(request)
        self.scheduler.kv_holding_waiting.prepend_requests(holding)
        self.scheduler.waiting.prepend_requests(fresh)

    def remove_request(self, request: Request) -> None:
        # Input metadata can change the computed frontier before removal, so
        # choose the queue by membership rather than the request's new state.
        if request in self.scheduler.kv_holding_waiting:
            self.scheduler.kv_holding_waiting.remove_request(request)
        else:
            self.scheduler.waiting.remove_request(request)
        self.scheduler.deferred_waiting.discard(request)

    remove = remove_request

    def remove_requests(self, requests: Iterable[Request]) -> None:
        requests = set(requests)
        self.scheduler.kv_holding_waiting.remove_requests(requests)
        self.scheduler.waiting.remove_requests(requests)
        self.scheduler.deferred_waiting.difference_update(requests)


class OmniSchedulerMixin(_SchedulerMixinBase):
    """Shared scheduler helpers for omni-specific request handling."""

    # Provided by the concrete vLLM scheduler.
    vllm_config: VllmConfig
    max_num_running_reqs: int
    requests: dict[str, Request]
    waiting: RequestQueue
    kv_holding_waiting: RequestQueue
    deferred_waiting: set[Request]
    running: list[Request]
    _pending_input_timeout_outputs: dict[str, tuple[int, OmniEngineCoreOutput]]
    _outputs_awaiting_stage_payload: dict[str, tuple[int, OmniEngineCoreOutput]]

    def _init_omni_connector_output_inbox(self) -> None:
        self._omni_connector_output_inbox: queue.SimpleQueue[OmniConnectorOutput] = queue.SimpleQueue()
        self._omni_connector_inbox_lock = threading.Lock()
        self._omni_connector_inbox_count = 0

    def enqueue_omni_connector_output(self, output: OmniConnectorOutput) -> None:
        """Accept a lightweight readiness event from the local runner thread."""
        with self._omni_connector_inbox_lock:
            self._omni_connector_output_inbox.put(output)
            self._omni_connector_inbox_count += 1

    # ------------------------------------------------------------------ #
    #  Shared scheduler/output helpers (lift the AR / generation duplicates)
    # ------------------------------------------------------------------ #

    def _talker_kstep_armed(self) -> bool:
        """True when this scheduler drives the Talker multi-frame decode.

        Both conditions come off the engine config: the stage must be the
        Talker (``model_config.model_stage == "tts"``) and it must carry the
        injected n-gram config whose ``num_speculative_tokens`` is exactly
        ``K - 1``. Interpretation is delegated to the shared
        ``talker_kstep_contract`` module -- the model-side gate resolves the
        same config through it, so the scheduler and the model cannot drift
        apart (a missing ``method`` is disabled on both sides, and the frame
        ceiling is enforced once).
        """
        cache = getattr(self, "_omni_talker_kstep_cache", None)
        if cache is None:
            # vLLM's Scheduler does not expose speculative_config as an
            # attribute and SchedulerConfig has no num_speculative_tokens
            # either, so the canonical engine-side source is vllm_config.
            # Reading anything else silently yields 0 drafts and this whole
            # guard never arms.
            vllm_cfg = getattr(self, "vllm_config", None)
            spec = getattr(self, "speculative_config", None)
            if spec is None:
                spec = getattr(vllm_cfg, "speculative_config", None) if vllm_cfg is not None else None
            model_cfg = getattr(vllm_cfg, "model_config", None)
            cache = self._omni_talker_kstep_cache = (
                talker_kstep_frames(getattr(model_cfg, "model_stage", None), spec, model_config=model_cfg) > 0
            )
        return cache

    def _enforce_kstep_span_uniformity(self, scheduler_output: SchedulerOutput) -> None:
        """Book uniform spans on the *scheduled* output before dispatch.

        The pre-schedule guard above reasons about request state, but the
        actual per-request frame count is only fixed inside upstream
        ``schedule()``: vllm v1/core/sched/scheduler.py derives each
        request's ``num_scheduled_spec_tokens`` from its own token budget
        (streaming placeholders, remaining budget), so one step can leave
        the scheduler with span widths like 4/5/5/6/6 -- which the talker
        multi-frame loop refuses, fatally.

        Exactly two booked shapes are executable on the static-shape decode
        backend -- q_len=1 and q_len=1+num_spec rows (the captured FULL
        graphs book exactly those two) -- so this pass rewrites the
        schedule into the one that needs no drafts:

        * single-frame: drop every draft so all decode rows book one row.
          A narrower multi-frame step is NOT a fallback: trimming to the
          batch minimum (10-09: a uniform 3-frame batch) leaves the runner
          no graph to replay and it stalls silently -- stage 1 emitted no
          chunks and stage 2 errored every request after a 600s wait. On a
          draftless step ``constant_drafts`` re-arms the full K-step, so
          one single-frame step is all the recovery the pipeline needs.

        CUDA eager execution with a dynamic draft lookup is the exception:
        for a pure decode batch, trim every row to the requested width before
        upstream books computed/in-flight tokens. Static graphs and NPU keep
        the full-or-single-frame guard above.

        Rows wider than 1 without drafts are prefill/extend rows; they may
        only coexist with single-frame decode rows, so any drafts go.
        """
        if not self._talker_kstep_armed():
            return
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        if not num_scheduled_tokens:
            return
        requests = getattr(self, "requests", {})
        if any(
            (request := requests.get(rid)) is not None
            and request.num_computed_tokens < len(getattr(request, "prompt_token_ids", ()) or ())
            for rid in spec_tokens
        ):
            # Upstream pads a resumed one-token prompt as if it were decode.
            # Venus's speech flush appends only <audio_bos>; those extra draft
            # rows have no condition embeddings. Drop drafts before booking
            # the step, keeping all real prefill rows and single-frame peers.
            for rid, drafts in spec_tokens.items():
                num_scheduled_tokens[rid] -= len(drafts)
            spec_tokens.clear()
            scheduler_output.total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
            return
        dynamic_lookup = getattr(self, "dynamic_sd_lookup", None)
        vllm_config = getattr(self, "vllm_config", None)
        device_config = getattr(vllm_config, "device_config", None)
        model_config = getattr(vllm_config, "model_config", None)
        dynamic_cuda = (
            dynamic_lookup is not None
            and getattr(device_config, "device_type", None) == "cuda"
            and getattr(model_config, "enforce_eager", False)
        )
        if dynamic_cuda:
            # The table is built for ``max_num_batched_tokens`` worth of rows
            # and its last entry carries forward; clamp so a batch larger than
            # the table cannot index past it.
            assert dynamic_lookup is not None  # narrowed by dynamic_cuda
            batch_index = min(len(num_scheduled_tokens), len(dynamic_lookup) - 1)
            target = int(dynamic_lookup[batch_index])
            max_drafts = int(getattr(self, "num_spec_tokens", 0) or 0)
            if not 0 <= target <= max_drafts:
                raise ValueError(f"Dynamic Talker draft count {target} is outside [0, {max_drafts}]")
            uniform_decode = len(spec_tokens) == len(num_scheduled_tokens) and all(
                len(drafts) >= target and num_scheduled_tokens[rid] == len(drafts) + 1
                for rid, drafts in spec_tokens.items()
            )
            if uniform_decode:
                for rid, drafts in list(spec_tokens.items()):
                    num_scheduled_tokens[rid] = target + 1
                    if target:
                        spec_tokens[rid] = drafts[:target]
                    else:
                        del spec_tokens[rid]
                scheduler_output.total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
                scheduler_output.num_spec_tokens_to_schedule = target
                return
        changed = False
        min_frames = None
        if any(n > 1 and rid not in spec_tokens for rid, n in num_scheduled_tokens.items()):
            # Mixed step: a prefill/extend row next to a drafted decode row
            # is exactly the non-uniform shape the runner dies on.
            if spec_tokens:
                for rid in spec_tokens:
                    num_scheduled_tokens[rid] = 1
                spec_tokens.clear()
                changed = True
                min_frames = 0
        elif spec_tokens:
            num_spec_tokens = int(getattr(self, "num_spec_tokens", 0) or 0)
            uniform_full = len(spec_tokens) == len(num_scheduled_tokens) and {len(v) for v in spec_tokens.values()} == {
                num_spec_tokens
            }
            if not uniform_full:
                # A narrower K-step is not executable: the static-shape decode
                # backend has no graph for q_len in (1, 1+num_spec), so a
                # trim-to-minimum rewrite stalls the runner silently. Drop
                # every draft and let the single-frame step re-arm the K-step
                # (constant_drafts re-drafts after a draftless step).
                for rid, v in spec_tokens.items():
                    if v:
                        num_scheduled_tokens[rid] -= len(v)
                spec_tokens.clear()
                changed = True
                min_frames = 0
        if changed:
            scheduler_output.total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
            logger.warning(
                "[kstep] booked spans were non-uniform; rewrote the step to a "
                "uniform %d-frame batch (%d rows, total=%d, per_req=%s) instead of "
                "feeding the multi-frame loop spans it declines",
                min_frames,
                len(num_scheduled_tokens),
                scheduler_output.total_num_scheduled_tokens,
                dict(num_scheduled_tokens),
            )

    def _init_omni_io_scheduling_state(self) -> None:
        """Initialize scheduler state shared by AR and generation stages."""
        # Use the same SchedulerOutput layout as the stage worker.
        model_config = self.vllm_config.model_config
        # Native-AR stages whose decode step feeds more than the sampled token
        # into the model declare "fail": a recompute preemption replays the
        # prompt from the token stream, which cannot rebuild that state.
        self.recompute_preemption_fails = getattr(model_config, "recompute_preemption", "allow") == "fail"
        self._native_data_plane = uses_native_mrv2_data_plane(model_config)
        self._native_resumable = uses_native_resumable_speech(model_config)
        self._pending_chunk_commits: list[OmniChunkCommit] = []
        self._resume_chunk_receivers: set[str] = set()
        self.chunk_transfer_adapter = (
            OmniChunkTransferAdapter(self.vllm_config)
            if getattr(model_config, "async_chunk", False) and not self._native_data_plane
            else None
        )
        self.input_coordinator: OmniSchedulingCoordinator | None = None
        if (
            self._native_data_plane
            and getattr(model_config, "async_chunk", False)
            # A downstream sender-only stage (e.g. MiniCPM-o's Talker, fed by
            # the orchestrator) has no connector input to wait for; parking
            # its requests for chunks would never release them.
            and (getattr(model_config, "stage_id", 0) == 0 or stage_receives_chunks(model_config))
        ):
            self.input_coordinator = OmniSchedulingCoordinator(
                scheduler_max_num_seqs=self.vllm_config.scheduler_config.max_num_seqs,
                stage_id=getattr(model_config, "stage_id", 0),
                async_chunk=True,
            )
        elif uses_full_payload_input_coordinator(model_config):
            self.input_coordinator = OmniSchedulingCoordinator(
                stage_id=getattr(model_config, "stage_id", 0),
            )
        self._latest_omni_connector_output: OmniConnectorOutput | None = None
        self._init_omni_connector_output_inbox()
        self._pending_data_plane_terminal_req_ids: set[str] = set()
        # Aborted, errored, and ignored requests. Wrapped onto the next
        # scheduler output so the runner can drop their pending payloads.
        self._discarded_req_ids: set[str] = set()
        # Async-chunk prewarm payloads popped in add_request, keyed by request
        # id; handed to the runner once by _wrap_omni_scheduler_output.
        self._pending_request_prewarms: dict[str, dict[str, Any]] = {}
        # Finished outputs of requests that return their stage payload; the
        # worker builds the payload a step after the finish.
        self._outputs_awaiting_stage_payload = {}
        # Optional per-stage pooling-output decoder hook (dotted path in
        # model_config); applied worker-side before IPC.
        self._pooling_output_decoder = None
        _decoder_path = getattr(model_config, "pooling_output_decoder", None)
        if _decoder_path:
            self._pooling_output_decoder = resolve_obj_by_qualname(str(_decoder_path))

    def _maybe_decode_pooling_output(self, request: Request, pooler_output: Any) -> Any:
        """Apply the stage's pooling-output decoder hook to the pooler tensor
        before IPC, or pass it through unchanged when none is configured.
        Decoder exceptions propagate; callers fail the request with
        FinishReason.ERROR rather than emitting an empty success."""
        if self._pooling_output_decoder is None:
            return pooler_output
        if pooler_output is None or getattr(request, "pooling_params", None) is None:
            return pooler_output
        if not isinstance(pooler_output, torch.Tensor):
            return pooler_output
        return self._pooling_output_decoder(
            pooler_output,
            request,
            self.vllm_config.model_config.hf_config,
        )

    def _free_input_coordinator_request(self, request_id: str) -> None:
        """Prune full-payload coordinator state for a completed request."""
        input_coordinator = getattr(self, "input_coordinator", None)
        if input_coordinator is not None:
            input_coordinator.free_finished_request(request_id)

    def _reset_streaming_session_replacement_state(self, session: Request) -> None:
        """Fence transport and async state that belongs to an old prompt."""
        session._omni_segment_generation = int(getattr(session, "_omni_segment_generation", 0) or 0) + 1
        adapter = getattr(self, "chunk_transfer_adapter", None)
        if adapter is not None:
            adapter.segment_finished_requests.discard(session.request_id)
            watermark = getattr(adapter, "requests_num_chunks_sent", None)
            if watermark is not None:
                watermark.pop(session.external_req_id, None)
        # In-flight outputs from the previous segment were optimistically
        # scheduled (async lookahead). Mark them stale so update_from_output
        # drops them instead of underflowing num_output_placeholders
        # (vLLM 0.27 a0c092ee72 removed async_tokens_to_discard). Seed in
        # SCHEDULED-token units — num_in_flight_tokens matches what each
        # pre-replacement frame will drain, so the counter reaches exactly
        # zero; a placeholder-based seed swallowed valid new-segment frames
        # whenever placeholder counts diverged from scheduled counts.
        # num_in_flight_tokens already includes any undrained stale share.
        # Assign instead of accumulating so callers that fenced the same
        # rollover before entering this helper do not count it twice.
        session.drop_stale_output = True
        session.num_stale_output_tokens = int(getattr(session, "num_in_flight_tokens", 0) or 0)
        session.num_output_placeholders = 0
        session.num_output_placeholder_steps = 0
        session.spec_token_ids = []

    def _finish_streaming_session_update(self, session: Request, update: StreamingUpdate) -> None:
        """Install payload metadata and send an updated session to admission."""
        cache = getattr(self, "_omits_kv_transfer_cache", None)
        if cache is not None:
            cache.pop(session.request_id, None)
        session.additional_information = update.additional_information or None
        session.model_intermediate_buffer = getattr(
            update,
            "model_intermediate_buffer",
            None,
        )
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

    def _replace_streaming_session(self, session: Request, update: StreamingUpdate) -> None:
        """Replace a downstream stage's placeholder with its next payload."""
        self._reset_streaming_session_replacement_state(session)
        session._output_token_ids.clear()
        # _all_token_ids is a TokenBuffer (array) since vLLM 0.34; it has no
        # .clear(), so empty it with the del-slice idiom the pin uses.
        del session._all_token_ids[:]
        new_prompt = update.prompt_token_ids or ()
        session._all_token_ids.extend(new_prompt)
        session.num_computed_tokens = 0
        session.prompt_token_ids = new_prompt
        session.update_block_hashes()
        session.num_prompt_tokens = len(new_prompt)
        self._finish_streaming_session_update(session, update)

    def _get_scheduler_extra_config(self) -> dict[str, Any]:
        """Resolve stage settings, with legacy connector values taking precedence."""
        connector_config = getattr(self.vllm_config.model_config, "stage_connector_config", None)
        extra = (
            connector_config.get("extra", connector_config)
            if isinstance(connector_config, dict)
            else getattr(connector_config, "extra", None)
        ) or {}
        additional = getattr(self.vllm_config, "additional_config", None)
        return {**(additional if isinstance(additional, dict) else {}), **extra}

    def _init_generation_coalescing(self, extra: Mapping[str, Any]) -> None:
        """Initialize shared batch settings from scheduler-resolved config.

        Runner, topology and scheduling-policy checks belong to each scheduler.
        """
        target = extra.get("generation_min_batch_size", 1)
        self._generation_min_batch_size = min(4, self.max_num_running_reqs) if target == "auto" else int(target)
        self._generation_max_wait_s = float(extra.get("generation_max_wait_ms", 0)) / 1000
        self._generation_always_wait_target_batch = extra.get("generation_always_wait_target_batch", False)
        self._generation_batch_deadline: float | None = None
        if not 1 <= self._generation_min_batch_size <= self.max_num_running_reqs:
            raise ValueError("generation_min_batch_size must be in [1, max_num_seqs]")
        if not math.isfinite(self._generation_max_wait_s) or self._generation_max_wait_s < 0:
            raise ValueError("generation_max_wait_ms must be finite and nonnegative")
        if not isinstance(self._generation_always_wait_target_batch, bool):
            raise ValueError("generation_always_wait_target_batch must be a boolean")

    def _generation_batch_ready(self, runnable: set[str]) -> bool:
        """Optionally cap the target at the registered request population."""
        target = self._generation_min_batch_size
        if getattr(self, "_generation_always_wait_target_batch", False):
            target = min(target, len(self.requests))
            return len(runnable) >= target
        return len(runnable) >= target or len(self.requests) < target

    def _get_coalescing_ready_request_ids(
        self, connector_outputs: Iterable[OmniConnectorOutput] = ()
    ) -> set[str] | None:
        """Snapshot input-ready IDs without consuming input or notifications.

        Return None for an unsupported input source, or an empty set for a
        supported source with no ready input. Orchestrator-fed stage zero uses
        queued request state; subclasses can override other input sources.
        It is also queried during coalescing policy initialization, before
        requests are registered.

        Native notifications may not yet be applied to the coordinator, so
        include the supplied outputs. Terminal signals allow final work to
        participate in coalescing. Callers retain responsibility for filtering
        stale, finished or in-flight requests and deciding execution eligibility.
        """
        # Legacy transport tracks readiness in the chunk-transfer adapter.
        adapter = self.chunk_transfer_adapter
        if adapter is not None and adapter.receives_chunks:
            return set(adapter.requests_with_ready_chunks)
        # Check for native connector input before using the shared fallback.
        coordinator = self.input_coordinator
        if not self._native_data_plane or coordinator is None or not coordinator.receives_chunks:
            # Stage zero receives prompts/appends from the orchestrator.
            # Parked streams stay excluded until an append resumes admission.
            model_config = getattr(getattr(self, "vllm_config", None), "model_config", None)
            if getattr(model_config, "stage_id", None) == 0:
                return {
                    request.request_id
                    for queue_name in ("waiting", "kv_holding_waiting")
                    for request in getattr(self, queue_name, ())
                    if request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                }
            return None
        # V2: combine native coordinator state with unapplied notifications.
        ready = set(coordinator.requests_with_ready_chunks)
        ready.update(coordinator.finished_requests)
        ready.update(coordinator.input_terminal_req_ids)
        ready.update(coordinator.segment_finished_req_ids)
        for output in connector_outputs:
            ready.update(output.chunk_ready_req_ids)
            ready.update(output.chunk_finished_req_ids)
            ready.update(
                req_id
                for req_id, update in output.request_metadata.items()
                if update.input_terminal or update.segment_finished
            )
        return ready

    def _async_chunk_transport_enabled(self) -> bool:
        return getattr(self, "chunk_transfer_adapter", None) is not None or bool(
            getattr(self, "_native_data_plane", False)
            and getattr(getattr(self, "input_coordinator", None), "_async_chunk", False)
        )

    def _get_async_chunk_reserved_running_slots(self) -> int:
        adapter = getattr(self, "chunk_transfer_adapter", None)
        live_requests = self.requests
        reserved_ids: set[str] = set()
        if adapter is not None:
            parked = getattr(adapter, "waiting_for_chunk_running_requests", ())
            held = getattr(adapter, "_held_non_active", ())
        else:
            coordinator = getattr(self, "input_coordinator", None)
            parked = getattr(coordinator, "_waiting_for_chunk_running", ())
            held = ()
        for request in parked:
            req_id = getattr(request, "request_id", None)
            if req_id is not None and req_id in live_requests:
                reserved_ids.add(req_id)
        for request in held:
            req_id = getattr(request, "request_id", None)
            if req_id is not None and req_id in live_requests:
                reserved_ids.add(req_id)
        return len(reserved_ids)

    # ------------------------------------------------------------------ #
    #  Shared scheduler/output helpers (lift the AR / generation duplicates)
    # ------------------------------------------------------------------ #
    def _release_replaced_streaming_prompt_cache(self, session: Request) -> None:
        """Discard cache state that belongs to a replaced prompt."""
        # A prompt replacement is not a normal streaming extension: none of
        # the old KV blocks or encoder state is valid for the new prompt. Use
        # the scheduler's block-free path so an in-flight GPU step is fenced
        # correctly before the blocks return to the pool.
        self._free_request_blocks(session)
        self.encoder_cache_manager.free(session)
        getattr(self, "_inflight_prefills", set()).discard(session)

    def _reset_ready_async_chunk_replacements(self) -> None:
        """Release stale cache state after an async-chunk prompt rollover."""
        adapter = getattr(self, "chunk_transfer_adapter", None)
        if adapter is None:
            return
        replaced_ids = getattr(adapter, "replaced_streaming_prompt_ids", None)
        ready_ids = getattr(adapter, "requests_with_ready_chunks", None)
        if not replaced_ids or not ready_ids:
            return

        for request_id in tuple(replaced_ids & ready_ids):
            request = self.requests.get(request_id)
            if request is None:
                replaced_ids.discard(request_id)
                continue
            # The streaming update may already have fenced this same in-flight
            # frame. Seed idempotently so the replacement does not count it twice.
            request.num_stale_output_tokens = int(getattr(request, "num_in_flight_tokens", 0) or 0)
            request.drop_stale_output = True
            request.num_output_placeholders = 0
            request.num_output_placeholder_steps = 0
            request.spec_token_ids = []
            self._release_replaced_streaming_prompt_cache(request)
            watermark = getattr(adapter, "requests_num_chunks_sent", None)
            if watermark is not None:
                watermark.pop(request.external_req_id, None)
            # Consume this marker after the one-time cache reset. The separate
            # ready-chunk marker remains until scheduler admission succeeds.
            replaced_ids.discard(request_id)

    def _drain_omni_connector_outputs(self) -> list[OmniConnectorOutput]:
        """Collect control messages in order, without changing request state."""
        connector_outputs: list[OmniConnectorOutput] = []
        inbox = getattr(self, "_omni_connector_output_inbox", None)
        lock = getattr(self, "_omni_connector_inbox_lock", None)
        if inbox is not None and lock is not None:
            with lock:
                while True:
                    try:
                        connector_outputs.append(inbox.get_nowait())
                    except queue.Empty:
                        break
                self._omni_connector_inbox_count = 0
        elif inbox is not None:
            while True:
                try:
                    connector_outputs.append(inbox.get_nowait())
                except queue.Empty:
                    break
        connector_output = getattr(self, "_latest_omni_connector_output", None)
        self._latest_omni_connector_output = None
        if connector_output is not None:
            connector_outputs.append(connector_output)
        return connector_outputs

    def _consume_pending_connector_output(self, model_mode: str) -> None:
        """Drain input notifications into the coordinator on the scheduler thread."""
        connector_outputs = self._drain_omni_connector_outputs()
        self._queue_permanent_send_failures(connector_outputs)

        # Attach returned payloads to held run outputs.
        awaiting = self._outputs_awaiting_stage_payload
        for output in connector_outputs:
            for req_id, stage_payload in output.stage_payloads.items():
                if req_id in awaiting:
                    awaiting[req_id][1].stage_payload = stage_payload

        input_coordinator = getattr(self, "input_coordinator", None)
        if input_coordinator is None:
            return
        request_metadata: dict[str, SchedulingMetadataUpdate] = {}
        chunk_ready_req_ids: set[str] = set()
        chunk_finished_req_ids: set[str] = set()
        stage_recv_req_ids: set[str] = set()
        for output in connector_outputs:
            for req_id, update in output.request_metadata.items():
                previous = request_metadata.get(req_id)
                if previous is not None and previous.replace_prompt:
                    update = replace(update, replace_prompt=True, resize_prompt_to=previous.resize_prompt_to)
                request_metadata[req_id] = update
            chunk_ready_req_ids.update(output.chunk_ready_req_ids)
            chunk_finished_req_ids.update(output.chunk_finished_req_ids)
            stage_recv_req_ids.update(output.stage_recv_req_ids)
        live_request_ids = self.requests.keys()
        request_metadata = {
            req_id: metadata for req_id, metadata in request_metadata.items() if req_id in live_request_ids
        }
        chunk_ready_req_ids.intersection_update(live_request_ids)
        chunk_finished_req_ids.intersection_update(live_request_ids)
        stage_recv_req_ids.intersection_update(live_request_ids)
        if model_mode == "ar" and getattr(self, "_native_data_plane", False) and input_coordinator.receives_chunks:
            for req_id, update in list(request_metadata.items()):
                request = self.requests.get(req_id)
                if (
                    request is None
                    or not update.terminal_without_input
                    or request.resumable
                    or request.num_computed_tokens > 0
                ):
                    continue
                request_metadata.pop(req_id)
                chunk_ready_req_ids.discard(req_id)
                chunk_finished_req_ids.discard(req_id)
                stage_recv_req_ids.discard(req_id)
                self._finish_without_input(request, "upstream finished without input")
        max_model_len = getattr(self, "max_model_len", 0)
        if model_mode == "ar" and max_model_len:
            for req_id in chunk_ready_req_ids | stage_recv_req_ids:
                request = self.requests[req_id]
                input_update = request_metadata.get(req_id)
                prompt_length = request.num_prompt_tokens
                if input_update is not None:
                    if input_update.prompt_token_ids is not None:
                        prompt_length = len(input_update.prompt_token_ids)
                    elif input_update.resize_prompt_to is not None:
                        prompt_length = input_update.resize_prompt_to
                if prompt_length + max(1, int(getattr(self, "num_sampled_tokens_per_step", 1) or 1)) > max_model_len:
                    self._finish_oversized_prompt(request, prompt_length)
                    request_metadata.pop(req_id, None)
                    chunk_ready_req_ids.discard(req_id)
                    chunk_finished_req_ids.discard(req_id)
                    stage_recv_req_ids.discard(req_id)
        if getattr(self, "_native_resumable", False) and input_coordinator.receives_chunks:
            for req_id, update in list(request_metadata.items()):
                request = self.requests.get(req_id)
                if request is None or not request.resumable:
                    continue
                # A delivered replacement may still be waiting for admission.
                # Its explicit False survives until the prompt is consumed.
                waiting_for_prompt = getattr(request, "_omni_waiting_native_prompt", request.num_computed_tokens == 0)
                if update.replace_prompt and update.resize_prompt_to is not None:
                    self._release_replaced_streaming_prompt_cache(request)
                    self._reset_streaming_session_replacement_state(request)
                    request._output_token_ids.clear()
                    del request._all_token_ids[:]
                    request.block_hashes.clear()
                    request.prompt_token_ids = []
                    request.num_computed_tokens = 0
                    request._omni_waiting_native_prompt = False
                elif model_mode == "ar" and waiting_for_prompt and (update.input_terminal or update.segment_finished):
                    # After the Talker stopped, a closing Thinker may only
                    # send a marker. There is no prompt or codec step to run.
                    request_metadata.pop(req_id)
                    chunk_ready_req_ids.discard(req_id)
                    chunk_finished_req_ids.discard(req_id)
                    if update.input_terminal:
                        self._finish_without_input(request)
                    else:
                        self._resume_chunk_receivers.add(req_id)
                    continue
                if update.input_terminal:
                    request.resumable = False
        if model_mode == "ar" and getattr(self, "_native_resumable", False):
            # A codec may reach EOS before the upstream segment marker
            # arrives. Only a new prompt can wake its next decode.
            chunk_ready_req_ids = {
                req_id
                for req_id in chunk_ready_req_ids
                if (request := self.requests.get(req_id)) is not None
                and not getattr(request, "_omni_waiting_native_prompt", False)
            }
        if request_metadata:
            input_coordinator.update_request_metadata(
                self.requests,
                request_metadata,
            )
        if input_coordinator._async_chunk:
            input_coordinator.process_pending_chunks(
                _OmniWaitingQueue(self),
                self.running,
                chunk_ready_req_ids,
                chunk_finished_req_ids,
            )
        else:
            input_coordinator.process_pending_full_payload_inputs(
                _OmniWaitingQueue(self),
                stage_recv_req_ids,
            )

    def _process_pending_omni_inputs(self, model_mode: str) -> None:
        """Apply pending connector inputs, timeouts, and async chunks."""
        self._consume_pending_connector_output(model_mode)
        self._process_permanent_send_failures()
        self._process_pending_input_timeouts()
        if self.chunk_transfer_adapter:
            self.chunk_transfer_adapter.process_pending_chunks(
                _OmniWaitingQueue(self),
                self.running,
                scheduler_requests=self.requests,
            )
            # Prompt-window contracts are finalized on this scheduler thread
            # and may surface a permanent receive failure.
            self._process_chunk_receive_failures()
            self._reset_ready_async_chunk_replacements()
            self._process_pending_chunk_timeouts()
            self._log_failed_chunk_sends()

    def _process_chunk_receive_failures(self) -> None:
        """Fail requests whose consumed streaming input violated its contract."""
        adapter = getattr(self, "chunk_transfer_adapter", None)
        collector = getattr(adapter, "collect_failed_receive_request_ids", None)
        if collector is None:
            return
        failures = collector()
        present_ids = {request_id for request_id in failures if request_id in self.requests}
        if not present_ids:
            return
        logger.error(
            "Marking %d request(s) as FINISHED_ERROR after invalid streaming input: %s",
            len(present_ids),
            {request_id: failures[request_id] for request_id in sorted(present_ids)},
        )
        self.finish_requests(present_ids, RequestStatus.FINISHED_ERROR)

    def _restore_omni_wait_queues(self) -> None:
        """Restore requests temporarily parked by Omni input gates."""
        if self.chunk_transfer_adapter:
            self.chunk_transfer_adapter.restore_queues(
                _OmniWaitingQueue(self),
                self.running,
                scheduler_requests=self.requests,
            )
        if self.input_coordinator:
            self.input_coordinator.restore_queues(_OmniWaitingQueue(self), self.running)

    def _queue_permanent_send_failures(self, connector_outputs: list[OmniConnectorOutput]) -> None:
        """Hold producer send give-ups until this scheduler step can emit them."""
        if not connector_outputs:
            return
        queued = getattr(self, "_queued_permanent_send_failures", None)
        if queued is None:
            queued = {}
            self._queued_permanent_send_failures = queued
        for output in connector_outputs:
            for req_id, failure in getattr(output, "permanent_send_failures", {}).items():
                queued.setdefault(req_id, failure)
            for req_id, failure in getattr(output, "permanent_recv_failures", {}).items():
                queued.setdefault(req_id, failure)

    def _process_permanent_send_failures(self) -> None:
        """Turn an exhausted connector send into a client-visible ERROR.

        Full-payload flush happens after the producer request has already
        left this scheduler, so ``finish_requests`` alone cannot reach the
        client. The ERROR output is attached later by
        ``_attach_finished_request_sets`` and the orchestrator fails the
        request from any stage. A request still scheduled here is finished
        as well, so its slot is released.
        """
        queued = getattr(self, "_queued_permanent_send_failures", None)
        if not queued:
            return
        failures, self._queued_permanent_send_failures = queued, {}
        pending = getattr(self, "_pending_input_timeout_outputs", None)
        if pending is None:
            pending = self._pending_input_timeout_outputs = {}
        still_local: list[str] = []
        for req_id, (client_index, reason) in failures.items():
            request = self.requests.get(req_id)
            if request is not None:
                client_index = request.client_index
                request.stop_reason = reason
                still_local.append(req_id)
            if req_id in pending:
                continue
            logger.error("Failing request %s after connector send gave up: %s", req_id, reason)
            pending[req_id] = (
                client_index,
                OmniEngineCoreOutput(
                    request_id=req_id,
                    new_token_ids=[],
                    finish_reason=FinishReason.ERROR,
                    stop_reason=reason,
                ),
            )
        if still_local:
            self.finish_requests(still_local, RequestStatus.FINISHED_ERROR)

    def _process_pending_input_timeouts(self) -> None:
        """Force-fail requests waiting on the full-payload coordinator too long.

        Called at the top of every ``schedule()`` cycle, right after
        ``_consume_pending_connector_output``.  Without this hook, a request
        whose producer dropped a payload would sit in the
        full-payload-input wait state indefinitely (the runner mixin
        protects ``_pending_load_reqs`` from prune sweeps).

        Reads ``_waiting_since`` timestamps maintained by the input
        coordinator and delegates to the base scheduler's
        ``finish_requests`` to mark expired requests FINISHED_ERROR.
        Disabled when ``DEFAULT_INPUT_WAIT_TIMEOUT_S`` is <= 0.

        Scope: only covers ``input_coordinator`` (full-payload path).
        Async-chunk requests park in ``chunk_transfer_adapter`` instead and
        are handled by ``_process_pending_chunk_timeouts`` below, which shares
        this timeout.
        """
        if DEFAULT_INPUT_WAIT_TIMEOUT_S <= 0:
            return
        input_coordinator = getattr(self, "input_coordinator", None)
        if input_coordinator is None:
            return
        timed_out_ids = input_coordinator.collect_timed_out_request_ids(timeout_s=DEFAULT_INPUT_WAIT_TIMEOUT_S)
        if not timed_out_ids:
            return
        present_ids = {req_id for req_id in timed_out_ids if req_id in self.requests}
        if not present_ids:
            return
        logger.warning(
            "Marking %d request(s) as FINISHED_ERROR after waiting > %.0fs for connector input: %s",
            len(present_ids),
            DEFAULT_INPUT_WAIT_TIMEOUT_S,
            sorted(present_ids),
        )
        self._finish_input_timeout_requests(present_ids)

    def _finish_input_timeout_requests(self, request_ids: set[str]) -> None:
        # Upstream finish_requests frees scheduler state, but does not emit
        # EngineCoreOutput. Keep an explicit ERROR for both AR and generation
        # callers, including a tick with no scheduled model work.
        pending = getattr(self, "_pending_input_timeout_outputs", None)
        if pending is None:
            pending = self._pending_input_timeout_outputs = {}
        for request_id in request_ids:
            request = self.requests[request_id]
            reason = f"Timed out waiting for connector input after {DEFAULT_INPUT_WAIT_TIMEOUT_S:g}s"
            request.stop_reason = reason
            pending[request_id] = (
                request.client_index,
                OmniEngineCoreOutput(
                    request_id=request_id,
                    new_token_ids=[],
                    finish_reason=FinishReason.ERROR,
                    stop_reason=reason,
                ),
            )
        self.finish_requests(request_ids, RequestStatus.FINISHED_ERROR)

    def _finish_without_input(self, request: Request, stop_reason: str | None = None) -> None:
        """Finish a request that never ran with one zero-token STOP output."""
        pending = getattr(self, "_pending_input_timeout_outputs", None)
        if pending is None:
            pending = self._pending_input_timeout_outputs = {}
        if stop_reason is not None:
            request.stop_reason = stop_reason
        pending[request.request_id] = (
            request.client_index,
            OmniEngineCoreOutput(
                request_id=request.request_id,
                new_token_ids=[],
                finish_reason=FinishReason.STOP,
                stop_reason=stop_reason,
            ),
        )
        self._pending_data_plane_terminal_req_ids.add(request.request_id)
        request.resumable = False
        self.finish_requests(request.request_id, RequestStatus.FINISHED_STOPPED)

    def reset_prefix_cache(self, reset_running_requests: bool = False, reset_connector: bool = False) -> bool:
        # Upstream uses drop_stale_output for both reset and KV-delivery
        # capacity preemption. Only the explicit reset operation may resume.
        self._resetting_prefix_cache = True
        try:
            return super().reset_prefix_cache(reset_running_requests, reset_connector)
        finally:
            self._resetting_prefix_cache = False

    def _preempt_request(
        self,
        request: Request,
        timestamp: float,
        drop_stale_output: bool = False,
    ) -> None:
        """Reclaim a preempted request instead of replaying it when the stage cannot.

        Upstream's only preemption mode is recompute: free the KV, zero
        ``num_computed_tokens`` and replay the prompt. That replay is lossy for
        a stage whose decode step feeds more than the sampled token into the
        model -- side-channel codes, per-request hidden state, vocoder progress
        -- because none of it is in the token stream. Requeueing such a request
        would restart it at frame 0 and splice two unrelated halves together.

        Under ``recompute_preemption="fail"`` the request is finished here with
        one terminal error instead, so the caller learns the output is
        truncated rather than receiving audio that silently restarts.
        """
        if not getattr(self, "recompute_preemption_fails", False) or getattr(self, "_resetting_prefix_cache", False):
            return super()._preempt_request(request, timestamp, drop_stale_output=drop_stale_output)
        if request.is_finished():
            return
        reason = (
            "Request was preempted and this stage cannot replay its decode state; "
            "the output generated so far is truncated. Raise the stage's "
            "gpu_memory_utilization or lower max_num_seqs to avoid preemption."
        )
        logger.warning(
            "Preempting request %s after %d computed token(s): %s",
            request.request_id,
            request.num_computed_tokens,
            reason,
        )
        pending = getattr(self, "_pending_input_timeout_outputs", None)
        if pending is None:
            pending = self._pending_input_timeout_outputs = {}
        pending[request.request_id] = (
            request.client_index,
            OmniEngineCoreOutput(
                request_id=request.request_id,
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                stop_reason=reason,
            ),
        )
        request.stop_reason = reason
        # Preserve upstream preemption's auxiliary-output lifecycle: finish_requests
        # removes the request before this step builds connector metadata.
        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        # The caller already popped this request from ``running``; freeing here
        # is what upstream's requeue path would otherwise do later.
        self.finish_requests([request.request_id], RequestStatus.FINISHED_ERROR)

    def _log_failed_chunk_sends(self) -> None:
        """Surface chunks the sender gave up on (R1.2 of #4855).

        ``save_loop`` pops a task with ``popleft()`` and never re-queues it, and
        ``connector.put`` can report failure without raising, so a dropped chunk
        is a give-up rather than a retry. Until this change the only trace was a
        warning that printed ``None`` for the request id, because the task dict
        has no ``request_id`` key.

        This only reports. Failing the request from here does not work: the
        producer is not the ``final_output`` stage, so an abort synthesized by
        ``finish_requests`` is not turned into a client-visible termination by
        ``Orchestrator._route_output`` (see the ``final_output`` guards there).
        Making a producer-side drop client-visible needs an orchestrator-side
        path like ``_fail_request_dead_stage``; the consumer's R1.1 deadline is
        what actually ends the request today.
        """
        adapter = getattr(self, "chunk_transfer_adapter", None)
        if adapter is None:
            return
        failures = adapter.collect_failed_send_request_ids()
        for request_id, reason in failures.items():
            if request_id in self.requests:
                logger.error(
                    "[OmniScheduler] req=%s: chunk send gave up (%s); the consumer will "
                    "fail on the stage-input deadline",
                    request_id,
                    reason,
                )
            else:
                # Drained but no longer scheduled here: the request finished or
                # was aborted between the failed send and this sweep. Still say
                # so -- collect_* empties the map, so staying quiet would make
                # this the one drop path in a change whose point is visibility.
                logger.warning(
                    "[OmniScheduler] req=%s: chunk send gave up (%s) after the request "
                    "left this scheduler (finished or aborted)",
                    request_id,
                    reason,
                )

    def _process_pending_chunk_timeouts(self) -> None:
        """Force-fail requests stalled in ``WAITING_FOR_CHUNK`` too long.

        The async-chunk counterpart of ``_process_pending_input_timeouts``,
        called right after ``chunk_transfer_adapter.process_pending_chunks``.
        Until now the chunk path had no safety net at all: the scheduler-side
        comment on the full-payload net said a similar guard "belongs in the
        chunk adapter", while the worker mixin assumed the full-payload net
        already covered it.  Only the first was true, so a dropped terminal
        chunk or a producer that exhausted its send retries parked the request
        forever (vllm-project/vllm-omni#3833).  Since ``async_chunk: true`` is
        the default for the flagship TTS pipelines, that was the default
        streaming path.

        Shares ``VLLM_OMNI_INPUT_WAIT_TIMEOUT_S`` with the full-payload net:
        one knob for "how long may a request wait for stage input", regardless
        of which transport carries it.  Disabled when the value is <= 0.
        """
        if DEFAULT_INPUT_WAIT_TIMEOUT_S <= 0:
            return
        adapter = getattr(self, "chunk_transfer_adapter", None)
        if adapter is None or not getattr(adapter, "receives_chunks", False):
            return
        timed_out_ids = adapter.collect_timed_out_request_ids(timeout_s=DEFAULT_INPUT_WAIT_TIMEOUT_S)
        if not timed_out_ids:
            return
        present_ids = {req_id for req_id in timed_out_ids if req_id in self.requests}
        if not present_ids:
            return
        logger.warning(
            "Marking %d request(s) as FINISHED_ERROR after stalling > %.0fs waiting for a chunk: %s",
            len(present_ids),
            DEFAULT_INPUT_WAIT_TIMEOUT_S,
            sorted(present_ids),
        )
        self._finish_input_timeout_requests(present_ids)

    def _capture_omni_connector_output(self, model_runner_output: Any) -> None:
        """Stash the model runner's omni_connector_output for next schedule().

        Called at the tail of every ``update_from_output()`` -- identical
        between AR and generation schedulers.  Only stashes the output;
        applying the metadata is the responsibility of
        ``_consume_pending_connector_output()`` at the start of the next
        ``schedule()`` cycle.  Applying it twice (once here, once on
        consume) is unsafe under ``update_request_metadata`` in
        generation mode, which resets ``prompt_token_ids`` /
        ``_output_token_ids`` / ``num_computed_tokens`` and would
        clobber any progress between the two calls.
        """
        omni_output = getattr(model_runner_output, "omni_connector_output", None)
        if omni_output is None:
            return
        self._latest_omni_connector_output = omni_output

    def _record_full_payload_discard(self, request: Request) -> None:
        """Remember a failed request so its pending full payload is dropped."""
        if getattr(request, "status", None) not in (
            RequestStatus.FINISHED_ABORTED,
            RequestStatus.FINISHED_ERROR,
            RequestStatus.FINISHED_IGNORED,
        ):
            return
        discarded = getattr(self, "_discarded_req_ids", None)
        if discarded is None:
            discarded = set()
            self._discarded_req_ids = discarded
        discarded.add(request.request_id)

    def _wrap_omni_scheduler_output(
        self,
        base: SchedulerOutput,
        *,
        finished_requests_needing_kv_transfer: dict | None = None,
        pending_input_registrations: list[OmniChunkRecvHandle] | None = None,
        data_plane_terminal_req_ids: set[str] | None = None,
        input_terminal_req_ids: set[str] | None = None,
    ) -> OmniSchedulerOutput:
        """Wrap a base ``SchedulerOutput`` in ``OmniSchedulerOutput``.

        Pulls each base ``SchedulerOutput`` dataclass field via ``getattr``
        and forwards optional omni-specific fields.  Lifted from 4 separate
        copy-pastes between AR (1) and generation (3) schedulers.
        """
        base_data = {name: getattr(base, name) for name in SchedulerOutput.__dataclass_fields__}
        input_coordinator = getattr(self, "input_coordinator", None)
        if pending_input_registrations is None:
            if input_coordinator is None:
                pending_input_registrations = []
            elif input_coordinator._async_chunk:
                pending_input_registrations = input_coordinator.pending_chunk_registrations
            else:
                pending_input_registrations = input_coordinator.pending_input_registrations
        if data_plane_terminal_req_ids is None:
            pending_terminal: set[str] = getattr(self, "_pending_data_plane_terminal_req_ids", set())
            data_plane_terminal_req_ids = set(pending_terminal)
            pending_terminal.clear()
        if input_coordinator is not None:
            scheduled_terminal_req_ids = input_coordinator.get_scheduled_input_terminal_req_ids(base)
            if input_terminal_req_ids is None:
                input_terminal_req_ids = scheduled_terminal_req_ids
            else:
                input_terminal_req_ids = set(input_terminal_req_ids).union(
                    scheduled_terminal_req_ids,
                )
            input_coordinator.postprocess_scheduler_output(base)
        # Every step drains, so each prewarm reaches the runner at most once and
        # ids freed since add_request are dropped here.
        pending_prewarms: dict[str, dict[str, Any]] = getattr(self, "_pending_request_prewarms", {})
        request_prewarms = [
            OmniRequestPrewarm(request_id=request_id, payload=payload)
            for request_id, payload in pending_prewarms.items()
            if request_id in self.requests
        ]
        pending_prewarms.clear()
        discarded_req_ids: set[str] | None = getattr(self, "_discarded_req_ids", None)
        if discarded_req_ids is None:
            finished_discarded_req_ids: set[str] = set()
        else:
            finished_discarded_req_ids = discarded_req_ids & set(base.finished_req_ids)
            discarded_req_ids.difference_update(finished_discarded_req_ids)
        scheduler_output = OmniSchedulerOutput(
            **base_data,
            finished_requests_needing_kv_transfer=finished_requests_needing_kv_transfer or {},
            pending_input_registrations=pending_input_registrations,
            data_plane_terminal_req_ids=data_plane_terminal_req_ids,
            input_terminal_req_ids=input_terminal_req_ids or set(),
            input_segment_finished_req_ids=(
                input_coordinator.segment_finished_req_ids.intersection(input_coordinator._scheduled_request_ids(base))
                if input_coordinator is not None
                else set()
            ),
            pending_request_prewarms=request_prewarms,
            chunk_commits=getattr(self, "_pending_chunk_commits", []),
            resume_chunk_receivers=getattr(self, "_resume_chunk_receivers", set()),
            discarded_req_ids=finished_discarded_req_ids,
        )
        self._pending_chunk_commits = []
        self._resume_chunk_receivers = set()
        OmniSchedulerMixin._duplex_stage_work_recorder(self).step_begin(scheduler_output, getattr(self, "requests", {}))
        return scheduler_output

    def _duplex_stage_work_recorder(self) -> DuplexStageWorkRecorder:
        # Lazy: __new__-constructed test schedulers skip __init__.
        recorder = getattr(self, "_duplex_stage_work", None)
        if recorder is None:
            recorder = DuplexStageWorkRecorder()
            self._duplex_stage_work = recorder
        return recorder

    def _attach_duplex_stage_work(
        self,
        scheduler_output: SchedulerOutput,
        engine_core_outputs: dict[int, EngineCoreOutputs],
    ) -> None:
        """Close this step's duplex work spans and attach them to its outputs (RFC #8325)."""
        OmniSchedulerMixin._duplex_stage_work_recorder(self).step_end(scheduler_output, engine_core_outputs)

    def _duplex_step_chunk(self, scheduler_output: SchedulerOutput, req_id: str) -> tuple[int, int] | None:
        """The duplex chunk ``req_id`` worked on in this step (RFC #8325), or None."""
        return OmniSchedulerMixin._duplex_stage_work_recorder(self).step_chunk(scheduler_output, req_id)

    def _rewrap_scheduled_new_reqs(self, scheduler_output: SchedulerOutput) -> None:
        """Attach Omni payloads without reconstructing existing Omni entries."""
        scheduler_output.scheduled_new_reqs = [  # type: ignore[assignment]
            data
            if isinstance(data, OmniNewRequestData)
            else OmniNewRequestData.from_base(data, self.requests.get(data.req_id))
            for data in scheduler_output.scheduled_new_reqs
        ]

    def _postprocess_omni_schedule_output(
        self,
        scheduler_output: SchedulerOutput,
        *,
        include_cached_payloads: bool = False,
        consume_chunks: bool = True,
    ) -> None:
        """Enrich new requests and apply async-chunk output bookkeeping."""
        self._rewrap_scheduled_new_reqs(scheduler_output)
        if not self.chunk_transfer_adapter:
            return
        if not consume_chunks:
            self.chunk_transfer_adapter.postprocess_scheduler_output(
                scheduler_output,
                self.requests if include_cached_payloads else None,
                consume_chunks=False,
            )
            return
        if include_cached_payloads:
            self.chunk_transfer_adapter.postprocess_scheduler_output(
                scheduler_output,
                self.requests,
            )
        else:
            self.chunk_transfer_adapter.postprocess_scheduler_output(scheduler_output)

    def _make_omni_engine_output(
        self,
        request: Request,
        *,
        new_token_ids: list[int],
        finish_reason: Any = None,
        new_logprobs: Any = None,
        new_prompt_logprobs_tensors: Any = None,
        prompt_token_id_logprobs: Any = None,
        pooling_output: Any = None,
        multimodal_output: Any = None,
        stop_reason: Any = None,
        prefill_stats: Any = None,
        kv_transfer_params: Any = None,
        ec_transfer_params: Any = None,
        routed_experts: Any = None,
        num_nans_in_logits: int = 0,
        is_segment_finished: bool | None = False,
        segment_generation: int | None = None,
        new_prompt_len_snapshot: int | None = None,
        num_generation_tokens: int | None = None,
        action_capture_payload: bytes | None = None,
        action_capture_expected: bool = False,
        error: Any = None,
    ) -> OmniEngineCoreOutput:
        """Build the common request-output envelope used by LLM schedulers."""
        pooling_output_payload = None
        if isinstance(pooling_output, dict):
            pooling_output_payload = serialize_additional_information(pooling_output)
            pooling_output = None
        if segment_generation is None:
            raw_generation = getattr(request, "_omni_segment_generation", None)
            if not isinstance(raw_generation, bool) and isinstance(raw_generation, int):
                segment_generation = raw_generation

        return OmniEngineCoreOutput(
            request_id=request.request_id,
            new_token_ids=new_token_ids,
            finish_reason=finish_reason,
            new_logprobs=new_logprobs,
            new_prompt_logprobs_tensors=new_prompt_logprobs_tensors,
            prompt_token_id_logprobs=prompt_token_id_logprobs,
            pooling_output=pooling_output,
            pooling_output_payload=pooling_output_payload,
            multimodal_output=multimodal_output,
            stop_reason=stop_reason,
            events=request.take_events(),
            prefill_stats=prefill_stats,
            kv_transfer_params=kv_transfer_params,
            ec_transfer_params=ec_transfer_params,
            trace_headers=request.trace_headers,
            routed_experts=routed_experts,
            num_nans_in_logits=num_nans_in_logits,
            is_segment_finished=is_segment_finished,
            segment_generation=segment_generation,
            new_prompt_len_snapshot=new_prompt_len_snapshot,
            num_generation_tokens=num_generation_tokens,
            action_capture_payload=action_capture_payload,
            action_capture_expected=action_capture_expected,
            error=error,
        )

    def _append_request_output(
        self,
        outputs: dict[int, list[EngineCoreOutput]],
        request: Request,
        **output_fields: Any,
    ) -> None:
        output = OmniSchedulerMixin._make_omni_engine_output(
            self,
            request,
            **output_fields,
        )
        if output.finish_reason in (FinishReason.STOP, FinishReason.LENGTH) and returns_stage_payload(
            request.additional_information
        ):
            self._outputs_awaiting_stage_payload[request.request_id] = (request.client_index, output)
            return
        outputs[request.client_index].append(output)

    def _has_connector_transfer_work(self) -> bool:
        """True when a send is still running or its failure has not been emitted.

        The producer request has usually left the scheduler before the
        background put finishes. Without this, the engine goes idle and the
        give-up stays stashed until some later request wakes it.
        """
        latest = getattr(self, "_latest_omni_connector_output", None)
        if latest is not None and (
            getattr(latest, "permanent_send_failures", None) or getattr(latest, "permanent_recv_failures", None)
        ):
            return True
        if getattr(self, "_queued_permanent_send_failures", None):
            return True
        # A give-up on the runner thread is queued here. Counting under the
        # same lock as the enqueue keeps the engine runnable until the next
        # schedule drains it. This is not "a send is still in flight": that
        # would make every successful background put keep execute_model spinning.
        return bool(getattr(self, "_omni_connector_inbox_count", 0))

    def has_requests(self) -> bool:
        """Keep stepping while a finished run request's output waits for its stage payload."""
        if (
            bool(self._outputs_awaiting_stage_payload)
            or bool(getattr(self, "_pending_chunk_commits", ()))
            or bool(getattr(self, "_pending_input_timeout_outputs", ()))
            or bool(getattr(self, "_resume_chunk_receivers", ()))
            or self._has_connector_transfer_work()
        ):
            return True
        parent = getattr(super(), "has_requests", None)
        return bool(parent()) if callable(parent) else False

    def _handle_failed_kv_load_outputs(
        self,
        failed_request_ids: set[str] | None,
        outputs: dict[int, list[EngineCoreOutput]],
    ) -> list[Request]:
        """Finish unrecoverable KV loads and emit their terminal outputs."""
        if not failed_request_ids or self.recompute_kv_load_failures:
            return []
        requests = [self.requests[req_id] for req_id in failed_request_ids]
        self.finish_requests(failed_request_ids, RequestStatus.FINISHED_ERROR)
        for request in requests:
            OmniSchedulerMixin._append_request_output(
                self,
                outputs,
                request,
                new_token_ids=[],
                finish_reason=request.get_finished_reason(),
            )
        return requests

    def _attach_finished_request_sets(
        self,
        engine_core_outputs: dict[int, EngineCoreOutputs],
        *,
        synthesize_abort_outputs: bool,
    ) -> None:
        """Attach finished IDs while keeping AR's synthetic-abort policy explicit."""
        pending = getattr(self, "_pending_input_timeout_outputs", None)
        if pending:
            for client_index, error_output in pending.values():
                output = engine_core_outputs.setdefault(client_index, EngineCoreOutputs())
                if not any(item.request_id == error_output.request_id for item in output.outputs):
                    output.outputs.append(error_output)
            pending.clear()

        # Emit held run outputs once their payload arrives.
        awaiting = self._outputs_awaiting_stage_payload
        for req_id, (client_index, held_output) in list(awaiting.items()):
            if held_output.stage_payload is not None:
                engine_core_outputs.setdefault(client_index, EngineCoreOutputs()).outputs.append(held_output)
                del awaiting[req_id]

        finished_req_ids = self.finished_req_ids_dict
        if not finished_req_ids:
            return
        for client_index, finished_set in finished_req_ids.items():
            output = engine_core_outputs.get(client_index)
            if output is None:
                output = EngineCoreOutputs()
                engine_core_outputs[client_index] = output
            if synthesize_abort_outputs:
                emitted = {item.request_id for item in output.outputs}
                output.outputs.extend(
                    EngineCoreOutput(req_id, [], finish_reason=FinishReason.ABORT)
                    for req_id in finished_set
                    if req_id not in emitted and req_id not in awaiting
                )
            output.finished_requests = finished_set
        finished_req_ids.clear()

    def _reject_invalid_grammar_tokens(self, request: Request, new_token_ids: list[int]) -> bool:
        """Mark rejected tokens terminal before callers capture the finish reason."""
        if not new_token_ids:
            return False
        # vllm 0.30 put the whole accept flow on the manager (``accept_tokens``);
        # on the 0.29 line it still lives inside the scheduler's own
        # ``update_from_output``, which this class overrides -- so replay that
        # flow here instead of losing the grammar advance entirely.
        manager = self.structured_output_manager
        accept_tokens = getattr(manager, "accept_tokens", None)
        if accept_tokens is not None:
            accepted = accept_tokens(request, new_token_ids)
        else:
            accepted = True
            if manager.should_advance(request, new_token_ids=new_token_ids):
                structured_req = getattr(request, "structured_output_request", None)
                grammar = getattr(structured_req, "grammar", None)
                if grammar is not None:
                    advance_token_ids = manager.trim_reasoning_for_advance(request, new_token_ids)
                    accepted = not advance_token_ids or bool(
                        grammar.accept_tokens(request.request_id, advance_token_ids)
                    )
        if accepted:
            return False
        logger.error(
            "Unexpected: grammar rejected tokens %s for request %s. Terminating request.",
            new_token_ids,
            request.request_id,
        )
        request.status = RequestStatus.FINISHED_ERROR
        request.resumable = False
        return True

    def _finish_error_requests(self, outputs: dict[int, list[EngineCoreOutput]]) -> None:
        """Drain grammar and encoder-cache errors into terminal outputs."""
        # Pin types this as dict[str, RequestError] and copies the payload onto
        # EngineCoreOutput.error. Snapshot first: replacing the attribute drops
        # the dict the caller still needs for the error field.
        grammar_error_reqs = getattr(self, "grammar_compile_error_reqs", None)
        if grammar_error_reqs is not None and not isinstance(grammar_error_reqs, dict):
            raise TypeError(
                "grammar_compile_error_reqs must be a dict of RequestError values, "
                f"got {type(grammar_error_reqs).__name__}"
            )
        request_errors: dict[str, Any] = dict(grammar_error_reqs) if isinstance(grammar_error_reqs, dict) else {}
        if isinstance(grammar_error_reqs, dict):
            self.grammar_compile_error_reqs: dict[str, Any] = {}
        error_req_ids = set(request_errors)
        encoder_cache_mismatch_reqs = getattr(self, "encoder_cache_mismatch_reqs", None)
        if encoder_cache_mismatch_reqs:
            error_req_ids.update(encoder_cache_mismatch_reqs)
            encoder_cache_mismatch_reqs.clear()
        ec_connector = getattr(self, "ec_connector", None)
        if ec_connector is not None:
            error_req_ids.update(ec_connector.take_unavailable_requests())
        if error_req_ids:
            for request in self.finish_requests(error_req_ids, RequestStatus.FINISHED_ERROR):
                OmniSchedulerMixin._append_request_output(
                    self,
                    outputs,
                    request,
                    new_token_ids=[],
                    finish_reason=request.get_finished_reason(),
                    error=request_errors.get(request.request_id),
                )

    def _remove_stopped_requests_from_queues(
        self,
        stopped_running_reqs: set[Request],
        stopped_preempted_reqs: set[Request],
    ) -> None:
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            # ``_handle_stopped_request`` re-enqueues a resumable segment as
            # WAITING_FOR_STREAMING_REQ before this cleanup runs.  A
            # downstream async-chunk request can have entered the update with
            # the older WAITING_FOR_CHUNK status, which puts it in
            # ``stopped_preempted_reqs``; deleting it here would immediately
            # undo the requeue and the receiver would never poll chunk 1.
            removable = {
                request
                for request in stopped_preempted_reqs
                if not (
                    request.resumable
                    and request.status
                    in (
                        RequestStatus.WAITING,
                        RequestStatus.WAITING_FOR_STREAMING_REQ,
                    )
                )
            }
            self.waiting.remove_requests(removable)
            self.kv_holding_waiting.remove_requests(removable)
            self.deferred_waiting.difference_update(removable)

    def _resume_native_chunk_receiver(self, request: Request) -> bool:
        coordinator = getattr(self, "input_coordinator", None)
        if (
            not getattr(self, "_native_resumable", False)
            or coordinator is None
            or not coordinator.receives_chunks
            or not request.resumable
        ):
            return False
        coordinator.segment_finished_req_ids.discard(request.request_id)
        coordinator.requests_with_ready_chunks.discard(request.request_id)
        self._resume_chunk_receivers.add(request.request_id)
        request._omni_waiting_native_prompt = True
        request.status = RequestStatus.WAITING
        self._enqueue_waiting_request(request)
        return True

    def _resume_downstream_chunk_receiver(self, request: Request) -> None:
        """Resume duplex connector polling without an external update."""
        adapter = self.chunk_transfer_adapter
        if adapter is None:
            return
        adapter.segment_finished_requests.discard(request.request_id)
        if (
            not adapter.receives_chunks
            or getattr(self.vllm_config.model_config, "session_mode", "turn") != "duplex"
            or request.status != RequestStatus.WAITING_FOR_STREAMING_REQ
        ):
            return
        # Connector-only resumes bypass the generation bump in _update_request_as_session.
        request._omni_segment_generation = int(getattr(request, "_omni_segment_generation", 0) or 0) + 1
        self.num_waiting_for_streaming_input -= 1
        request.status = RequestStatus.WAITING
        self.deferred_waiting.discard(request)
        self.kv_holding_waiting.remove_requests((request,))
        self._enqueue_waiting_request(request)

    def _aggregate_kv_connector_stats(
        self,
        kv_connector_output: Any,
    ) -> KVConnectorStats | None:
        stats = kv_connector_output.kv_connector_stats if kv_connector_output else None
        if self.connector:
            scheduler_stats = self.connector.get_kv_connector_stats()
            if scheduler_stats is not None and not scheduler_stats.is_empty():
                stats = stats.aggregate(scheduler_stats) if stats is not None else scheduler_stats
        return stats

    def _publish_kv_cache_events(self) -> None:
        events = self.kv_cache_manager.take_events()
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)
        if events:
            self.kv_event_publisher.publish(KVEventBatch(ts=time.time(), events=events))

    def _attach_scheduler_stats(
        self,
        engine_core_outputs: dict[int, EngineCoreOutputs],
        spec_decoding_stats: SpecDecodingStats | None,
        kv_connector_stats: KVConnectorStats | None,
        cudagraph_stats: CUDAGraphStat | None,
        perf_stats: PerfStats | None,
    ) -> None:
        pending = getattr(self, "_pending_kv_connector_stats", None)
        if pending is not None:
            kv_connector_stats = pending.aggregate(kv_connector_stats) if kv_connector_stats is not None else pending
        stats = self.make_stats(
            spec_decoding_stats,
            kv_connector_stats,
            cudagraph_stats,
            perf_stats,
        )
        if stats is None:
            self._pending_kv_connector_stats = (
                kv_connector_stats if kv_connector_stats is not None and self.collect_stats else None
            )
            return
        self._pending_kv_connector_stats = None
        if (output := next(iter(engine_core_outputs.values()), None)) is None:
            engine_core_outputs[0] = output = EngineCoreOutputs()
        output.scheduler_stats = stats

    def add_request(self, request: Request) -> None:
        """Route a terminal streaming update that lands on a parked session.

        Upstream ``Scheduler.add_request`` turns "final update (``resumable``
        is False) arrives while the session sits in
        ``WAITING_FOR_STREAMING_REQ``" into a local
        ``finish_requests(FINISHED_ABORTED)``. That is fine for a stage whose
        output the orchestrator forwards, but an async-chunk *sender* also
        owes its downstream stage a terminal chunk: the receiver learns that a
        stream ended only from a connector payload carrying ``finished``, and
        an abort emits none. The downstream stage then parks in
        ``WAITING_FOR_CHUNK`` until ``VLLM_OMNI_INPUT_WAIT_TIMEOUT_S`` (600s by
        default), long after the client's own deadline -- the realtime
        async-chunk hang in vllm-project/vllm-omni#6670.

        Whether this races is timing, not configuration: the stage parks only
        when its own stop beats both the upstream terminal chunk and the
        orchestrator's terminal update, a window of tens of milliseconds at
        the end of the last segment. Emit the terminal chunk here so the
        downstream stage terminates on the payload path either way.

        A new request id also has its async-chunk prewarm payload moved into
        scheduler state (see ``_take_async_chunk_prewarm``).
        """
        # Review P2-1 reject gate: the K-step in-model codec sampler has no
        # reader for logit_bias / allowed_token_ids (the talker_codec_sample
        # filter implements censoring/penalties/temperature/min-p/top-k/top-p
        # only). The engine applies both fields to the 6562-wide codec logits
        # on a single-frame stage, so a request setting either would decode
        # differently than the same request on a single-frame deployment,
        # silently. Honoring them needs a LogitBiasState-style per-request
        # machine the codec path does not have; finish the request as
        # FINISHED_ERROR instead of letting it diverge unnoticed.
        if self._talker_kstep_armed():
            sp = getattr(request, "sampling_params", None)
            unsupported = [
                name for name in ("logit_bias", "allowed_token_ids") if sp is not None and getattr(sp, name, None)
            ]
            if unsupported:
                logger.warning(
                    "Rejecting request %s: %s not supported by the K-step codec "
                    "sampler (no reader in the in-model filter); the request "
                    "would decode differently than on a single-frame stage.",
                    request.request_id,
                    ", ".join(unsupported),
                )
                super().add_request(request)
                self.finish_requests([request.request_id], RequestStatus.FINISHED_ERROR)
                return
        finishes_on_next_stop = _request_finishes_on_next_stop(request)
        if finishes_on_next_stop:
            setattr(request, _FINISH_ON_NEXT_STOP_ATTR, True)
        existing = self.requests.get(request.request_id)
        if existing is None:
            # Only a fresh prewarm placeholder carries the payload; streaming
            # updates re-add a live id and are left untouched.
            self._take_async_chunk_prewarm(request)
            _initialize_resumable_segment_generation(request)
        else:
            if finishes_on_next_stop:
                setattr(existing, _FINISH_ON_NEXT_STOP_ATTR, True)
            if existing.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                adapter = None if getattr(request, "resumable", False) else self._adapter_owing_terminal(existing)
                if adapter is not None:
                    self._finish_parked_streaming_session(existing, adapter)
                    return
                if getattr(self, "_native_resumable", False) and not request.resumable:
                    self._pending_data_plane_terminal_req_ids.add(existing.request_id)
                    existing.resumable = False
                    self.finish_requests(existing.request_id, RequestStatus.FINISHED_STOPPED)
                    return
        super().add_request(request)

    def _finish_oversized_prompt(self, request: Request, prompt_length: int) -> None:
        """Emit a request-local error when a stage cannot accommodate its input."""
        reason = (
            f"Stage input prompt has {prompt_length} tokens and cannot fit sampling room "
            f"within max_model_len={self.max_model_len}. "
            "Increase this stage's max_model_len to accommodate the upstream payload."
        )
        logger.error("Rejecting request %s: %s", request.request_id, reason)
        request.stop_reason = reason
        pending = getattr(self, "_pending_input_timeout_outputs", None)
        if pending is None:
            pending = self._pending_input_timeout_outputs = {}
        pending[request.request_id] = (
            request.client_index,
            OmniEngineCoreOutput(
                request_id=request.request_id,
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                stop_reason=reason,
            ),
        )
        self.finish_requests([request.request_id], RequestStatus.FINISHED_ERROR)

    def _take_async_chunk_prewarm(self, request: Request) -> None:
        """Pop the ``ASYNC_CHUNK_PREWARM_NS.*`` entries off a new request.

        The orchestrator ships the prewarm as flat dotted keys in the
        placeholder's additional_information. Taking them out here keeps them
        out of the runner's per-request buffer; the deserialized namespace is
        held in ``_pending_request_prewarms`` until the next scheduler output.
        A malformed payload is dropped: the prewarm is only an optimization.
        """
        pending: dict[str, dict[str, Any]] | None = getattr(self, "_pending_request_prewarms", None)
        if pending is None:
            pending = self._pending_request_prewarms = {}
        # A reused id must not inherit an aborted request's undrained payload.
        pending.pop(request.request_id, None)

        info = getattr(request, "additional_information", None)
        if isinstance(info, AdditionalInformationPayload):
            entries = info.entries
        elif isinstance(info, dict):
            entries = info
        else:
            return
        picked = {
            key: value
            for key, value in entries.items()
            if isinstance(key, str) and key.startswith(_ASYNC_CHUNK_PREWARM_PREFIX)
        }
        if not picked:
            return
        remaining = {key: value for key, value in entries.items() if key not in picked}
        # serialize_payload maps an empty payload to None, so a placeholder
        # that carried only the prewarm looks exactly as it would without it.
        if not remaining:
            request.additional_information = None
        elif isinstance(info, AdditionalInformationPayload):
            request.additional_information = AdditionalInformationPayload(entries=remaining)
        else:
            request.additional_information = remaining

        # An OmniPayload TypedDict or a plain dict; both are Mappings.
        payload: Mapping[str, Any]
        try:
            if isinstance(info, AdditionalInformationPayload):
                payload = deserialize_payload(AdditionalInformationPayload(entries=picked))
            else:
                payload = unflatten_payload(picked)
        except Exception as exc:
            logger.debug("Dropping malformed async-chunk prewarm for request %s: %s", request.request_id, exc)
            return
        prewarm = payload.get(ASYNC_CHUNK_PREWARM_NS)
        if not isinstance(prewarm, dict) or not prewarm:
            logger.debug("Dropping malformed async-chunk prewarm for request %s.", request.request_id)
            return
        pending[request.request_id] = prewarm

    def _adapter_owing_terminal(self, request: Request) -> OmniChunkTransferAdapter | None:
        """The adapter that owes *request*'s downstream stage a terminal chunk.

        Sender ownership starts when the first chunk is queued, before the
        background thread initializes its chunk counter. A prewarmed receiver
        needs a terminal even if that first chunk has not been sent yet.

        A 2150 segment stop may already have dropped the sender token. The
        producer stage still owes that terminal; ``has_active_sender`` alone
        would abort a parked close with no ``finished`` chunk, and the
        downstream vocoder waits until the client times out. That no-sender
        fallback is only for a parked request already stamped
        finish-on-next-stop. Unstamped MiniCPM-style sessions keep the old
        ``has_active_sender``-only behavior. Receiver-only final stages never
        queue sends, so they never match.
        """
        adapter = getattr(self, "chunk_transfer_adapter", None)
        if adapter is None:
            return None
        external_req_id = getattr(request, "external_req_id", None) or request.request_id
        if adapter.has_active_sender(external_req_id):
            return adapter
        if not _request_finishes_on_next_stop(request):
            return None
        sends = getattr(adapter, "custom_process_next_stage_input_func", None) is not None
        if getattr(adapter, "receives_chunks", False) and not sends:
            return None
        return adapter

    def _finish_parked_streaming_session(self, request: Request, adapter: OmniChunkTransferAdapter) -> None:
        """End a parked async-chunk session with a downstream terminal chunk."""
        request.resumable = False
        # A segment stop already advanced the adapter's dedup watermark to
        # ``generation + 1`` for the segment that never arrived. Claim that
        # generation, exactly as ``_update_request_as_session`` would have,
        # or ``save_async`` drops this chunk as a late duplicate.
        request._omni_segment_generation = int(getattr(request, "_omni_segment_generation", 0) or 0) + 1
        # ``force_request_finished``: the terminal must be enqueued *before*
        # ``finish_requests``, which skips requests that already report
        # ``is_finished()``.
        adapter.save_async(
            None,
            request,
            is_segment_finished=False,
            force_request_finished=True,
        )
        self.finish_requests(request.request_id, RequestStatus.FINISHED_STOPPED)

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        """Finish requests and clean all Omni-owned queue/coordinator state."""
        if isinstance(request_ids, str):
            target_request_ids = {request_ids}
        elif request_ids is None:
            target_request_ids = set(self.requests)
        else:
            if isinstance(request_ids, Iterator):
                request_ids = tuple(request_ids)
            target_request_ids = set(request_ids)

        deferred_waiting_ids = {r.request_id for r in self.deferred_waiting}
        pre_adapter_streaming_wait_ids = {
            rid
            for rid in target_request_ids & deferred_waiting_ids
            if (req := self.requests.get(rid)) is not None
            and (
                req.status == RequestStatus.WAITING_FOR_STREAMING_REQ
                or (getattr(req, "resumable", False) and req.status == RequestStatus.FINISHED_STOPPED)
            )
        }

        if chunk_transfer_adapter := getattr(self, "chunk_transfer_adapter", None):
            chunk_transfer_adapter.finish_requests(request_ids, finished_status, self.requests)

        # A run request whose output is held already finished; dropping the output aborts it.
        if request_ids is None:
            self._outputs_awaiting_stage_payload.clear()
        else:
            for request_id in target_request_ids:
                if request_id in self._outputs_awaiting_stage_payload:
                    del self._outputs_awaiting_stage_payload[request_id]

        self._realign_request_status_to_queues(
            request_ids,
            pre_adapter_streaming_wait_ids=pre_adapter_streaming_wait_ids,
        )
        finished = super().finish_requests(request_ids, finished_status)
        self._purge_finished_from_running(target_request_ids)
        self._resync_streaming_input_counter()

        pending_prewarms = getattr(self, "_pending_request_prewarms", None)
        for request in finished:
            self._free_input_coordinator_request(request.request_id)
            if pending_prewarms:
                pending_prewarms.pop(request.request_id, None)
        return finished

    def make_stats(self, *args, **kwargs) -> SchedulerStats | None:
        now = time.monotonic()
        if now - getattr(self, "_last_stats_time", 0.0) < _STATS_INTERVAL_S:
            return None
        self._last_stats_time = now
        return super().make_stats(*args, **kwargs)

    def _realign_request_status_to_queues(
        self,
        request_ids: str | Iterable[str] | None,
        *,
        pre_adapter_streaming_wait_ids: set[str] | None = None,
    ) -> None:
        """Realign ``request.status`` to actual queue membership.

        ``OmniChunkTransferAdapter._process_chunk_queue`` stamps
        ``requests_origin_status[req.id] = WAITING`` (or ``RUNNING``) when
        first parking a request in a chunk-transfer deque. On the next
        tick, when the chunk arrives, ``_process_chunk_queue`` sets
        ``request.status = target_status`` and continues, but
        ``requests_origin_status`` is left at its first-park value -- no
        hook updates it on the ``waiting → running`` admit transition
        that ``super().schedule()`` later performs. The table stays
        stale until the request makes another deque round-trip.

        If an abort lands in the gap between admit and the next deque
        round-trip, ``chunk_transfer_adapter.finish_requests`` reads the
        stale ``WAITING`` from ``requests_origin_status``, stomps it
        onto ``request.status``, and the upstream
        ``Scheduler.finish_requests`` else branch silently fails to
        remove from ``self.running`` -- the request stays alive in
        ``self.running`` and the worker's ``input_batch`` slot leaks.
        After ``max_num_seqs`` such aborts every new request hangs at
        ``chunks=0`` until the client times out.

        Realign here: if a request lives in ``self.running`` but its
        status is not ``RUNNING``, set it to ``RUNNING``; symmetrically
        flip ``RUNNING → WAITING`` when the request is actually in
        ``self.waiting``. A resumable segment stop still held in
        ``self.kv_holding_waiting`` is restored to
        ``WAITING_FOR_STREAMING_REQ`` so upstream also balances its
        paused-session counter. Because adapter cleanup may restore a
        connector-owned request's prior status first, ``finish_requests``
        snapshots these counter-bearing rows before invoking the adapter.
        This is a localized safety net for
        ``requests_origin_status`` staleness on the admit transition;
        it does not touch the adapter's invariants and is complementary
        to the chunk-transfer-adapter deque purge that already runs
        inside ``process_pending_chunks`` / ``restore_queues``.

        Note on scope: only the ``async_chunk`` path actually triggers
        the ``requests_origin_status`` staleness this helper repairs.
        When ``async_chunk`` is disabled, no chunk-transfer round-trip
        occurs between admit and finish, so the realignment walk is a
        cheap O(n) no-op over an already-aligned set. The call is kept
        unconditional in ``finish_requests`` to (a) keep the abort path
        uniform and (b) defend any future configuration that re-enables
        chunk transfer from rediscovering the same regression.

        See https://github.com/vllm-project/vllm-omni/pull/3774 and the
        residual-hang reproduction discussed in that PR.
        """
        # Mirror the upstream Scheduler.finish_requests resolution of
        # ``request_ids`` so realignment touches exactly the set that
        # ``super().finish_requests`` will then walk.
        if isinstance(request_ids, str):
            ids_to_align: Iterable[str] = (request_ids,)
        elif request_ids is None:
            ids_to_align = list(self.requests.keys())
        else:
            ids_to_align = list(request_ids)

        if not ids_to_align:
            return

        running_ids = {r.request_id for r in self.running}
        waiting_ids = {r.request_id for queue in (self.waiting, self.kv_holding_waiting) for r in queue}
        deferred_waiting_ids = {r.request_id for r in self.deferred_waiting}

        for rid in ids_to_align:
            req = self.requests.get(rid)
            if req is None:
                continue
            # A persistent Session may be closed after its current segment
            # reached FINISHED_STOPPED but while it is still owned by a live
            # scheduler/connector queue. vLLM skips already-finished requests
            # in finish_requests(), leaking the KV and worker slot. Only
            # recover requests with positive queue ownership; an off-queue
            # terminal can legitimately be waiting for deferred block free.
            resumable_segment_stop = bool(
                getattr(req, "resumable", False) and req.status == RequestStatus.FINISHED_STOPPED
            )
            streaming_wait = (
                rid in pre_adapter_streaming_wait_ids
                if pre_adapter_streaming_wait_ids is not None
                else resumable_segment_stop
            )
            if req.is_finished() and not (resumable_segment_stop or streaming_wait):
                continue
            if rid in deferred_waiting_ids and streaming_wait:
                req.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            elif rid in running_ids and req.status != RequestStatus.RUNNING:
                req.status = RequestStatus.RUNNING
            elif rid in waiting_ids and (req.status == RequestStatus.RUNNING or resumable_segment_stop):
                req.status = RequestStatus.WAITING

    def _purge_finished_from_running(self, target_request_ids: set[str] | None = None) -> None:
        """Defensive post-finish sweep of ``self.running``.

        Belt-and-suspenders to ``_realign_request_status_to_queues``:
        even after status realignment lets upstream
        ``Scheduler.finish_requests`` pick the right removal branch,
        a future regression or an unexpected ``status`` mid-transition
        could still leave already-finished entries in ``self.running``.
        Sweeping here guarantees the worker's ``input_batch`` slot is
        not pinned by a freed request.

        Complementary to ``_realign_request_status_to_queues``: realign
        is preventive (fix ``status`` before ``super().finish_requests``
        so the right branch fires); this purge is defensive (sweep the
        residue after ``super().finish_requests`` so any stale entries
        are reclaimed).

        A resumable ``FINISHED_STOPPED`` request may legitimately remain
        in ``self.running`` between realtime segments. Preserve such a
        request unless it belongs to this finish call. Other finished or
        untracked entries are stale and can be swept defensively.

        When ``target_request_ids`` is ``None`` or empty, every resumable
        ``FINISHED_STOPPED`` entry is preserved. Production
        ``finish_requests`` always passes its resolved finish set.

        In-place via ``self.running[:] = ...`` for minor consistency
        with idiomatic vLLM scheduler mutation; upstream
        ``Scheduler.finish_requests`` itself rebinds ``self.running``,
        so list identity across the whole call is not preserved -- the
        slice form is just to avoid an extra rebind inside this helper.

        Assumes the upstream V1 invariant that scheduler ticks are
        serialized on a single thread; in-place mutation here is no more
        racy than the rest of the scheduler under that assumption.

        See https://github.com/vllm-project/vllm-omni/pull/3774
        discussion.
        """
        if not self.running:
            return
        target_request_ids = target_request_ids or set()

        def keep_running(req: Request) -> bool:
            if req.request_id not in self.requests:
                return False
            if not req.is_finished():
                return True
            resumable_segment_stop = bool(
                getattr(req, "resumable", False) and req.status == RequestStatus.FINISHED_STOPPED
            )
            return resumable_segment_stop and req.request_id not in target_request_ids

        self.running[:] = [req for req in self.running if keep_running(req)]

    def _drop_aborted_queued_requests(self) -> None:
        for request_queue in (self.waiting, self.kv_holding_waiting):
            aborted = [req for req in request_queue if req.status == RequestStatus.FINISHED_ABORTED]
            if aborted:
                request_queue.remove_requests(aborted)
                self.deferred_waiting.difference_update(aborted)
        self.running[:] = [req for req in self.running if req.status != RequestStatus.FINISHED_ABORTED]

    def _resync_streaming_input_counter(self) -> None:
        counter = getattr(self, "num_waiting_for_streaming_input", None)
        if counter is None:
            return
        parked = sum(
            1
            for queue in (getattr(self, "waiting", None), getattr(self, "kv_holding_waiting", None))
            if queue
            for request in queue
            if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        )
        if parked != counter:
            logger.debug("[Omni] resynced streaming-input counter %s -> %s", counter, parked)
            self.num_waiting_for_streaming_input = parked
