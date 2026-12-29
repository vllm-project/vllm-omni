# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from queue import Full, Queue
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.logger import init_logger

from vllm_omni.core.sched.omni_scheduling_coordinator import uses_native_resumable_speech
from vllm_omni.core.sched.output import OmniChunkCommit
from vllm_omni.data_entry_keys import OmniPayload, flatten_payload, returns_stage_payload, unflatten_payload
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.worker.delivery import (
    DeliveryTimeoutError,
    OmniDeliveryManager,
)
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    should_accumulate_full_payload_output,
)
from vllm_omni.worker.payload_span import get_tensor_span, merge_tensor_spans

if TYPE_CHECKING:
    from vllm_omni.outputs import OmniModelRunnerOutput


@dataclass
class _NativeRequestState:
    request_id: str
    external_req_id: str
    prompt_token_ids: list[int]
    additional_information: Any = None
    model_intermediate_buffer: Any = None
    sampling_params: Any = None
    num_computed_tokens: int = 0
    resumable: bool = False
    segment_generation: int | None = None
    client_index: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    finished: bool = False
    output_stopped: bool = False
    skip_chunk_send: bool = False
    # Set by ``abort_requests``: the scheduler ended the request outside its
    # own output (cancel, error or a parked close), so the runner has no
    # finish reason. MiniCPM-o duplex Talkers only end this way.
    aborted: bool = False

    def accept_tokens(self, token_ids: list[int]) -> None:
        """Fence publications past the sampled stop, before scheduler ACK.

        Async scheduling may already have executed another step when the
        scheduler consumes EOS. Keep the terminating step's payload, but do
        not publish the later steps while lifecycle reservations drain.
        Resumable requests keep their segment boundaries owned by the scheduler.
        """
        params = self.sampling_params
        stop_ids = set(getattr(params, "stop_token_ids", None) or ())
        if not getattr(params, "ignore_eos", False):
            stop_ids.update(getattr(params, "_all_stop_token_ids", ()) or ())
        min_tokens = getattr(params, "min_tokens", 0) or 0
        max_tokens = getattr(params, "max_tokens", None)
        for token_id in token_ids:
            self.output_token_ids.append(int(token_id))
            if not self.resumable and (
                (len(self.output_token_ids) >= min_tokens and token_id in stop_ids)
                or (max_tokens is not None and len(self.output_token_ids) >= max_tokens)
            ):
                self.output_stopped = True
                break

    def snapshot(
        self,
        *,
        include_token_history: bool,
        sampled_token_ids: list[int] | None = None,
        perf_chunk: tuple[int, int] | None = None,
    ) -> SimpleNamespace:
        prompt = list(self.prompt_token_ids) if include_token_history else []
        output = list(self.output_token_ids) if include_token_history else []
        finished = self.finished
        request = SimpleNamespace(
            request_id=self.request_id,
            req_id=self.request_id,
            external_req_id=self.external_req_id,
            prompt_token_ids=prompt,
            output_token_ids=output,
            all_token_ids=prompt + output,
            output_token_count=len(self.output_token_ids),
            output_stopped=self.output_stopped,
            last_output_token_id=self.output_token_ids[-1] if self.output_token_ids else None,
            # A ledger tail can belong to an earlier segment. Only these ids
            # were accepted with the payload being published now.
            sampled_token_ids=list(sampled_token_ids or ()),
            additional_information=self.additional_information,
            model_intermediate_buffer=self.model_intermediate_buffer,
            _omni_duplex_perf_chunk=perf_chunk,
            sampling_params=self.sampling_params,
            num_computed_tokens=self.num_computed_tokens,
            client_index=self.client_index,
            resumable=False if finished else self.resumable,
            aborted=self.aborted,
        )
        request.is_finished = lambda: finished
        return request


@dataclass(frozen=True)
class _NativeOutputBatch:
    req_ids: list[str]
    inter_stage_outputs: list[Any | None] | None
    sampled_token_ids: list[list[int]] | None
    perf_chunks: dict[str, tuple[int, int]] | None = None
    full_payload_token_ranges: dict[str, tuple[int, int]] | None = None
    full_payload_prefix_cache_keys: dict[str, frozenset[str]] | None = None


_NATIVE_OUTPUT_STOP = object()
_NATIVE_OUTPUT_QUEUE_DEPTH = 8
_DEFAULT_DELIVERY_TIMEOUT_S = 30.0
_DEFAULT_SHUTDOWN_TIMEOUT_S = 5.0
logger = init_logger(__name__)


def _final_stage_id_from_additional_information(payload: object) -> int | None:
    """Best-effort ``omni_final_stage_id`` from request metadata.

    Missing or malformed metadata returns None so the native send path stays
    unchanged. Bools are rejected because ``bool`` is a subclass of ``int``.
    """
    if payload is None:
        return None
    value: object
    if isinstance(payload, Mapping):
        value = payload.get("omni_final_stage_id")
    else:
        entries = getattr(payload, "entries", None)
        if not isinstance(entries, Mapping):
            return None
        entry = entries.get("omni_final_stage_id")
        if entry is None:
            return None
        value = getattr(entry, "scalar_data", None)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


class OmniRunnerDataPlane(OmniConnectorModelRunnerMixin):
    """MRv2-owned stage transport and request-side payload state."""

    def __init__(self, vllm_config: Any, model_config: Any) -> None:
        self._native_requests: dict[str, _NativeRequestState] = {}
        self._native_output_lock = threading.RLock()
        self._native_send_lock = threading.Lock()
        # Leaf lock (never nests any other lock) synchronizing _native_requests
        # membership and permanent-send-failure flags across _native_output_lock
        # and _native_send_lock without lock-order inversion.
        self._native_state_lock = threading.Lock()
        self._native_failed_send_req_ids: set[str] = set()
        self._native_outputs_in_flight: dict[str, int] = defaultdict(int)
        self._native_terminal_pending: set[str] = set()
        # External ids released by the orchestrator while still live here.
        self._deferred_shm_releases: set[str] = set()
        # Stage payload builders read the stage config through
        # ``_get_model_config()`` (e.g. Qwen3-Omni's Thinker reads
        # ``hf_config.talker_config.accept_hidden_layer``).
        self.vllm_config = vllm_config
        self.model_config = model_config
        self.scheduler_max_num_seqs = int(
            getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 1) or 1
        )
        self._supports_pending_generation = bool(getattr(model_config, "supports_pending_generation", False))
        self.init_omni_connectors(model_config=model_config)
        self._delivery_manager = OmniDeliveryManager(
            delivery_timeout_s=self._connector_delivery_timeout(),
            shutdown_timeout_s=_DEFAULT_SHUTDOWN_TIMEOUT_S,
        )
        self._can_send = (
            self._custom_process_func is not None
            if self._async_chunk
            else should_accumulate_full_payload_output(model_config, self._custom_process_func)
        )
        self._native_resumable = uses_native_resumable_speech(model_config)
        spec_config = getattr(vllm_config, "speculative_config", None)
        self.uses_dflash = spec_config is not None and spec_config.method == "dflash"
        self._pending_streaming_prefills: dict[str, Any] = {}
        self._paused_chunk_receivers: set[str] = set()
        self._chunk_receiver_handles: dict[str, Any] = {}
        self._uncommitted_payloads: dict[str, deque[Any]] = {}
        self._uncommitted_perf_chunks: dict[str, deque[tuple[int, int] | None]] = {}
        self._start_output_worker(max_pending_batches=_NATIVE_OUTPUT_QUEUE_DEPTH)

    def _request_omits_chunk_send_to_next_stage(self, payload: Any) -> bool:
        """True when this request has no downstream stage consumer.

        ``omni_return_stage_payload`` still ships the stage payload.
        Missing or malformed metadata keeps sending.
        """
        final_stage_id = _final_stage_id_from_additional_information(payload)
        stage_id = getattr(self, "_stage_id", 0)
        if (
            final_stage_id is None
            or isinstance(stage_id, bool)
            or not isinstance(stage_id, int)
            or final_stage_id > stage_id
        ):
            return False
        return not returns_stage_payload(payload)

    def _connector_delivery_timeout(self) -> float:
        config = getattr(getattr(self, "_omni_connector", None), "config", None)
        extra = config.get("extra", {}) if isinstance(config, dict) else {}
        value = extra.get("delivery_timeout_s", _DEFAULT_DELIVERY_TIMEOUT_S)
        try:
            timeout = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid connector delivery_timeout_s: {value!r}") from error
        if timeout <= 0:
            raise ValueError("connector delivery_timeout_s must be positive")
        return timeout

    def _create_send_completion(self, *, request_id: str, put_key: str) -> Any:
        return self._delivery_manager.create_ticket(
            request_id=request_id,
            put_key=put_key,
        )

    def _start_output_worker(self, *, max_pending_batches: int) -> None:
        if max_pending_batches <= 0:
            raise ValueError("max_pending_batches must be positive")
        self._native_output_queue: Queue[_NativeOutputBatch | object] = Queue(maxsize=max_pending_batches)
        self._native_complete_lock = threading.Lock()
        self._native_output_error_lock = threading.Lock()
        self._native_output_error: BaseException | None = None
        self._connector_send_error_sink = self._record_output_error
        self._native_output_closed = False
        stage_id = getattr(self, "_stage_id", "unknown")
        self._native_output_worker: threading.Thread | None = threading.Thread(
            target=self._output_worker_loop,
            name=f"omni-native-output-{stage_id}",
            daemon=True,
        )
        self._native_output_worker.start()

    def _record_output_error(self, error: BaseException) -> None:
        first_error = False
        with self._native_output_error_lock:
            if self._native_output_error is None:
                self._native_output_error = error
                first_error = True
        if first_error:
            manager = getattr(self, "_delivery_manager", None)
            if manager is not None:
                manager.quarantine(error)

    def _raise_output_error(self) -> None:
        with self._native_output_error_lock:
            error = self._native_output_error
        if error is not None:
            raise RuntimeError(f"native output worker failed: {error}") from error

    def _output_worker_loop(self) -> None:
        while True:
            batch = self._native_output_queue.get()
            try:
                if batch is _NATIVE_OUTPUT_STOP:
                    return
                if self._native_output_error is not None:
                    continue
                assert isinstance(batch, _NativeOutputBatch)
                with self._native_complete_lock:
                    self.complete_outputs(
                        req_ids=batch.req_ids,
                        inter_stage_outputs=batch.inter_stage_outputs,
                        sampled_token_ids=batch.sampled_token_ids,
                        perf_chunks=batch.perf_chunks,
                        full_payload_token_ranges=batch.full_payload_token_ranges,
                        full_payload_prefix_cache_keys=batch.full_payload_prefix_cache_keys,
                    )
            except BaseException as error:
                self._record_output_error(error)
            finally:
                self._native_output_queue.task_done()

    def publish_output(self, output: OmniModelRunnerOutput) -> None:
        """Enqueue a materialized batch and remove transported output aliases."""
        self._publish_output(output, inline_complete=False)

    def publish_output_inline(self, output: OmniModelRunnerOutput) -> None:
        """Complete a materialized batch inline on the caller's background worker when safe."""
        self._publish_output(output, inline_complete=True)

    def _is_local_atomic_shm_sender(self) -> bool:
        """True when outgoing transfers use the local atomic SharedMemoryConnector."""
        connector = getattr(self, "_omni_connector", None)
        if connector is None or not getattr(connector, "_atomic_dir", None):
            return False
        from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

        return type(connector) is SharedMemoryConnector and "put" not in vars(connector)

    def _publish_output(self, output: OmniModelRunnerOutput, *, inline_complete: bool) -> None:
        inter_stage_outputs = getattr(output, "inter_stage_outputs", None)
        req_ids = list(output.req_ids)
        sampled = getattr(output, "sampled_token_ids", None)
        if getattr(self, "_native_resumable", False) and self._can_send:
            # Materialization precedes scheduler consumption. Keep tensor
            # ownership here and publish only after the scheduler checks EOS.
            eligible = []
            perf_chunks = getattr(output, "_duplex_perf_chunks", None) or {}
            with self._native_output_lock:
                uncommitted_perf_chunks = self._uncommitted_perf_chunks_map()
                for index, req_id in enumerate(req_ids):
                    if req_id in self._uncommitted_payloads:
                        payload = inter_stage_outputs[index] if inter_stage_outputs is not None else None
                        self._uncommitted_payloads[req_id].append(payload)
                        uncommitted_perf_chunks.setdefault(req_id, deque()).append(perf_chunks.get(req_id))
                    else:
                        eligible.append(index)
            req_ids = [req_ids[index] for index in eligible]
            queued_payloads = [inter_stage_outputs[index] for index in eligible] if inter_stage_outputs else None
            sampled = [sampled[index] for index in eligible] if sampled is not None else None
        else:
            queued_payloads = inter_stage_outputs
        full_ranges = getattr(output, "full_payload_token_ranges", None)
        full_prefix_keys = getattr(output, "full_payload_prefix_cache_keys", None)
        completed_inline = False
        if (
            inline_complete
            and req_ids
            and not getattr(self, "_native_resumable", False)
            and getattr(self.enqueue_outputs, "__func__", None) is OmniRunnerDataPlane.enqueue_outputs
            and getattr(self, "_native_complete_lock", None) is not None
            and hasattr(self, "_native_output_queue")
            and (not self._can_send or self._is_local_atomic_shm_sender())
        ):
            self._raise_output_error()
            if self._native_output_closed:
                raise RuntimeError("native output worker is closed")
            queue = self._native_output_queue
            with self._native_complete_lock:
                run_inline = False
                with queue.all_tasks_done:
                    if queue.unfinished_tasks == 0 and not self._native_output_closed:
                        queue.unfinished_tasks += 1
                        run_inline = True
                if run_inline:
                    try:
                        if self._native_output_error is None:
                            self.complete_outputs(
                                req_ids=req_ids,
                                inter_stage_outputs=queued_payloads,
                                sampled_token_ids=sampled,
                                perf_chunks=output._duplex_perf_chunks,
                                full_payload_token_ranges=(dict(full_ranges) if full_ranges is not None else None),
                                full_payload_prefix_cache_keys=(
                                    {req_id: frozenset(keys) for req_id, keys in full_prefix_keys.items()}
                                    if full_prefix_keys is not None
                                    else None
                                ),
                            )
                    except BaseException as error:
                        self._record_output_error(error)
                    finally:
                        queue.task_done()
                    self._raise_output_error()
                    completed_inline = True
        if not completed_inline:
            self.enqueue_outputs(
                req_ids=req_ids,
                inter_stage_outputs=queued_payloads,
                sampled_token_ids=sampled,
                perf_chunks=output._duplex_perf_chunks,
                full_payload_token_ranges=full_ranges,
                full_payload_prefix_cache_keys=full_prefix_keys,
            )
        # Clear only after enqueueing succeeds: the queue retains the payload.
        # Keep independent pooling results and inline output without a send path.
        if inter_stage_outputs is not None and output.pooler_output is inter_stage_outputs and self._can_send:
            output.pooler_output = None
            if not self._async_chunk and bool(
                getattr(
                    getattr(self, "_custom_process_func", None),
                    "_suppress_client_multimodal_outputs",
                    False,
                )
            ):
                output.multimodal_outputs = None
        output.inter_stage_outputs = None

    def enqueue_outputs(
        self,
        *,
        req_ids: list[str],
        inter_stage_outputs: list[Any | None] | None,
        sampled_token_ids: list[list[int]] | None,
        perf_chunks: dict[str, tuple[int, int]] | None = None,
        full_payload_token_ranges: dict[str, tuple[int, int]] | None = None,
        full_payload_prefix_cache_keys: dict[str, frozenset[str]] | None = None,
    ) -> None:
        """Transfer one completed model batch to the ordered output worker."""
        self._raise_output_error()
        if self._native_output_closed:
            raise RuntimeError("native output worker is closed")
        if not req_ids:
            return
        batch = _NativeOutputBatch(
            req_ids=req_ids,
            inter_stage_outputs=inter_stage_outputs,
            sampled_token_ids=sampled_token_ids,
            perf_chunks=perf_chunks,
            full_payload_token_ranges=(
                dict(full_payload_token_ranges) if full_payload_token_ranges is not None else None
            ),
            full_payload_prefix_cache_keys=(
                {req_id: frozenset(keys) for req_id, keys in full_payload_prefix_cache_keys.items()}
                if full_payload_prefix_cache_keys is not None
                else None
            ),
        )
        while True:
            try:
                self._native_output_queue.put(batch, timeout=0.1)
                break
            except Full:
                self._raise_output_error()
        self._raise_output_error()

    def drain_outputs(self) -> None:
        queue = self._native_output_queue
        pending_batches = max(1, queue.qsize() + 1)
        timeout_s = self._delivery_manager.delivery_timeout_s * pending_batches
        deadline = time.monotonic() + timeout_s
        while queue.unfinished_tasks:
            self._raise_output_error()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                error = DeliveryTimeoutError(
                    "native output queue drain timed out after "
                    f"{timeout_s:.3f}s with {queue.unfinished_tasks} "
                    "unfinished batch(es)"
                )
                self._record_output_error(error)
                self._raise_output_error()
            with queue.all_tasks_done:
                if queue.unfinished_tasks:
                    queue.all_tasks_done.wait(timeout=min(0.05, remaining))
        self._raise_output_error()

    def _stop_output_worker(self) -> None:
        worker = getattr(self, "_native_output_worker", None)
        if worker is None:
            return
        self._native_output_closed = True
        self._delivery_manager.shutdown(RuntimeError("MRv2 output worker shutdown"))
        deadline = time.monotonic() + self._delivery_manager.shutdown_timeout_s
        while worker.is_alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                self._native_output_queue.put(
                    _NATIVE_OUTPUT_STOP,
                    timeout=min(0.05, remaining),
                )
                break
            except Full:
                continue
        worker.join(timeout=max(0.0, deadline - time.monotonic()))
        if worker.is_alive():
            raise RuntimeError("MRv2 output worker did not stop within its shutdown deadline")
        self._native_output_worker = None

    def _uses_resumable_commits(self, resumable: bool) -> bool:
        return resumable and self._native_resumable and self._can_send

    def register_request(self, request_data: Any) -> None:
        self._raise_output_error()
        req_id = str(request_data.req_id)
        external_req_id = str(getattr(request_data, "external_req_id", None) or req_id)
        with self._native_output_lock:
            segment_generation = getattr(request_data, "segment_generation", None)
            previous = self._native_requests.get(req_id)
            request_resumable = bool(getattr(request_data, "resumable", False))
            # Computed tokens may be nonzero for both an append and preemption.
            # Only a new segment identity replaces the prompt/metadata ledger.
            if previous is not None and (
                not (previous.resumable or request_resumable) or segment_generation == previous.segment_generation
            ):
                if previous.resumable and int(getattr(request_data, "num_computed_tokens", 0) or 0) == 0:
                    # Same-generation preemption replays the prompt from zero.
                    # Rebuild only unpublished prefill rows; keep token history,
                    # output reservations and queued scheduler commits intact.
                    self._pending_streaming_prefills.pop(previous.external_req_id, None)
                return
            if self._uses_resumable_commits(request_resumable) and self.is_data_transfer_rank():
                # Only the connector sender can commit materialized outputs.
                self._uncommitted_payloads.setdefault(req_id, deque())
                self._uncommitted_perf_chunks_map().setdefault(req_id, deque())
            if req_id not in self._uncommitted_payloads:
                self._native_outputs_in_flight.pop(req_id, None)
            self._native_terminal_pending.discard(req_id)
            info = getattr(request_data, "additional_information", None)
            omits_send = self._request_omits_chunk_send_to_next_stage(info)
            with self._state_lock():
                skip_chunk_send = omits_send or req_id in self._failed_send_req_ids()
                self._native_requests[req_id] = _NativeRequestState(
                    request_id=req_id,
                    external_req_id=external_req_id,
                    skip_chunk_send=skip_chunk_send,
                    prompt_token_ids=list(getattr(request_data, "prompt_token_ids", None) or []),
                    additional_information=info,
                    model_intermediate_buffer=getattr(request_data, "model_intermediate_buffer", None),
                    sampling_params=getattr(request_data, "sampling_params", None),
                    num_computed_tokens=int(getattr(request_data, "num_computed_tokens", 0) or 0),
                    resumable=request_resumable,
                    segment_generation=segment_generation,
                    client_index=int(getattr(request_data, "client_index", 0) or 0),
                )

    def _uncommitted_perf_chunks_map(self) -> dict[str, deque[tuple[int, int] | None]]:
        perf = getattr(self, "_uncommitted_perf_chunks", None)
        if perf is None:
            perf = self._uncommitted_perf_chunks = {}
        return perf

    def _state_lock(self) -> threading.Lock:
        lock = getattr(self, "_native_state_lock", None)
        if lock is None:
            lock = self._native_state_lock = threading.Lock()
        return lock

    def _failed_send_req_ids(self) -> set[str]:
        failed = getattr(self, "_native_failed_send_req_ids", None)
        if failed is None:
            failed = self._native_failed_send_req_ids = set()
        return failed

    def _on_permanent_send_failure(self, req_id: str) -> None:
        # Never acquire _native_output_lock here: complete_outputs() holds
        # _native_send_lock without _native_output_lock, while emit_chunks(),
        # abort_requests(), request_terminal(), and commit_resumable_outputs()
        # acquire _native_output_lock -> _native_send_lock.
        with self._state_lock():
            self._failed_send_req_ids().add(req_id)
            state = self._native_requests.get(req_id)
            if state is not None:
                state.skip_chunk_send = True

    def reset_request_checkpoint(self, req_id: str, target_tokens: int) -> None:
        """Align native resumable tracking after a hybrid checkpoint rollback.

        Drops any uncommitted draft payloads for ``req_id`` and rewinds
        ``num_computed_tokens`` to ``target_tokens`` so subsequent prefills
        continue cleanly from the restored boundary.
        """
        with self._native_output_lock:
            pending = self._uncommitted_payloads.get(req_id)
            if pending is not None:
                while pending:
                    pending.popleft()
                    self._release_output_reservation(req_id)
            pending_perf = getattr(self, "_uncommitted_perf_chunks", {}).get(req_id)
            if pending_perf is not None:
                pending_perf.clear()
            self._native_terminal_pending.discard(req_id)
            state = self._native_requests.get(req_id)
            if state is not None:
                state.num_computed_tokens = int(target_tokens)
                state.output_token_ids.clear()

    def commit_resumable_outputs(self, commits: list[OmniChunkCommit]) -> None:
        """Deliver pending spans in scheduler order, before registering the next prompt."""
        self._raise_output_error()
        with self._native_output_lock:
            batch_entries: list[tuple[Any, Any | None]] = []
            batch_req_ids: set[str] = set()
            batch_seg_finished_ext_ids: list[str] = []
            batch_req_finished_ids: list[str] = []

            def flush_batch() -> None:
                if batch_entries:
                    entries = list(batch_entries)
                    batch_entries.clear()
                    self._send_chunk_entries(entries)
                if batch_seg_finished_ext_ids:
                    for ext_id in batch_seg_finished_ext_ids:
                        self._code_prompt_token_ids.pop(ext_id, None)
                        self._ramp_chunk_count.pop(ext_id, None)
                    batch_seg_finished_ext_ids.clear()
                if batch_req_finished_ids:
                    finished = list(batch_req_finished_ids)
                    batch_req_finished_ids.clear()
                    self._cleanup_finished_entries(finished)
                batch_req_ids.clear()

            for commit in commits:
                if commit.request_id in batch_req_ids:
                    flush_batch()
                state = self._native_requests.get(commit.request_id)
                pending = self._uncommitted_payloads.get(commit.request_id)
                if state is None or pending is None:
                    continue
                if not pending:
                    flush_batch()
                    raise RuntimeError(f"Missing resumable output for {commit.request_id}")
                payload = pending.popleft()
                pending_perf = getattr(self, "_uncommitted_perf_chunks", {}).get(commit.request_id)
                perf_chunk = pending_perf.popleft() if pending_perf else None
                self._release_output_reservation(commit.request_id)
                if commit.discard:
                    continue
                with self._state_lock():
                    skip_send = state.skip_chunk_send
                if not skip_send:
                    state.accept_tokens(commit.token_ids)
                    state.finished = commit.request_finished
                    snapshot = state.snapshot(
                        include_token_history=True,
                        sampled_token_ids=commit.token_ids,
                        perf_chunk=perf_chunk,
                    )
                    snapshot.is_segment_finished = commit.segment_finished
                    batch_entries.append((snapshot, unflatten_payload(payload) if payload is not None else None))
                    batch_req_ids.add(commit.request_id)
                if commit.segment_finished:
                    batch_seg_finished_ext_ids.append(state.external_req_id)
                    state.output_token_ids.clear()
                    batch_req_ids.add(commit.request_id)
                if commit.request_finished:
                    self._native_terminal_pending.discard(commit.request_id)
                    batch_req_finished_ids.append(commit.request_id)
                    batch_req_ids.add(commit.request_id)
            flush_batch()

    def reserve_outputs(self, req_ids: list[str]) -> None:
        """Keep request state alive until deferred runner outputs are consumed."""
        self._raise_output_error()
        # Native TP executors materialize async output on the replying leader
        # only. A peer rank never completes a deferred publication hold.
        if not self.is_data_transfer_rank():
            return
        with self._native_output_lock:
            for req_id in dict.fromkeys(req_ids):
                state = self._native_requests.get(req_id)
                if state is None:
                    continue
                if self._uses_resumable_commits(state.resumable) and req_id not in self._uncommitted_payloads:
                    continue
                self._native_outputs_in_flight[req_id] += 1

    def _release_output_reservation(self, req_id: str) -> None:
        """Release one output hold while the caller holds the native output lock."""
        in_flight = self._native_outputs_in_flight.get(req_id, 0)
        if in_flight > 1:
            self._native_outputs_in_flight[req_id] = in_flight - 1
        elif in_flight == 1:
            self._native_outputs_in_flight.pop(req_id, None)

    def _ready_terminal_requests(self) -> set[str]:
        return {
            req_id for req_id in self._native_terminal_pending if self._native_outputs_in_flight.get(req_id, 0) == 0
        }

    def _emit_ready_terminals(self) -> int:
        ready = self._ready_terminal_requests()
        if not ready:
            return 0
        emitted = self.emit_chunks(
            req_ids=[],
            inter_stage_outputs=None,
            sampled_token_ids=None,
            terminal_req_ids=ready,
        )
        self._native_terminal_pending.difference_update(ready)
        for req_id in ready:
            self._native_outputs_in_flight.pop(req_id, None)
        return emitted

    def request_terminal(self, req_ids: set[str]) -> int:
        """Emit terminal markers only after all deferred outputs are enqueued."""
        self._raise_output_error()
        with self._native_output_lock:
            skipped = []
            for req_id in req_ids - self._native_requests.keys():
                payload = self.get_local_stage_payload(req_id)
                if payload is None or not self._payload_finished(payload):
                    continue
                if payload["meta"].get("skip_generation") is True:
                    skipped.append(req_id)
            relayed = 0
            if skipped:
                if self._can_send and self._omni_connector is not None and self.is_data_transfer_rank():
                    entries = [
                        (
                            SimpleNamespace(req_id=rid, additional_information=None),
                            {"meta": {"finished": torch.tensor(True), "skip_generation": True}},
                        )
                        for rid in skipped
                    ]
                    with self._native_send_lock:
                        relayed = self._publish_chunk_cohort(entries, wait_for_delivery=True)
                self._cleanup_finished_entries(skipped)
            if getattr(self, "_native_resumable", False) and self._can_send:
                for req_id in req_ids - self._native_requests.keys():
                    handle = self._chunk_receiver_handles.get(req_id)
                    if handle is not None:
                        # A prewarmed receiver may have received only a
                        # terminal marker, without ever getting a GPU slot.
                        with self._state_lock():
                            self._native_requests[req_id] = _NativeRequestState(
                                request_id=req_id,
                                external_req_id=handle.external_req_id or req_id,
                                prompt_token_ids=[],
                                skip_chunk_send=req_id in self._failed_send_req_ids(),
                                client_index=int(getattr(handle, "client_index", 0) or 0),
                            )
            self._native_terminal_pending.update(req_id for req_id in req_ids if req_id in self._native_requests)
            return relayed + self._emit_ready_terminals()

    def abort_requests(self, req_ids: set[str]) -> int:
        """Cancel deferred outputs and terminate each live request once."""
        with self._native_output_lock:
            active_req_ids = {req_id for req_id in req_ids if req_id in self._native_requests}
            # Receivers are registered before requests acquire model slots.
            # Cancelling during that interval must still stop recv polling.
            for req_id in req_ids - active_req_ids:
                self._paused_chunk_receivers.discard(req_id)
                self._chunk_receiver_handles.pop(req_id, None)
                # Drop the pending payload before cleanup can flush it.
                self._pending_full_payload_send.pop(req_id, None)
                self.cleanup_finished_request(req_id)
            if not active_req_ids:
                return 0
            for req_id in active_req_ids:
                self._native_requests[req_id].aborted = True
                self._native_outputs_in_flight.pop(req_id, None)
                self._native_terminal_pending.discard(req_id)
                # Cancellation must not flush a partially accumulated utterance.
                self._pending_full_payload_send.pop(req_id, None)
                self._drop_full_payload_token_end(req_id)
            return self.emit_chunks(
                req_ids=[],
                inter_stage_outputs=None,
                sampled_token_ids=None,
                terminal_req_ids=active_req_ids,
            )

    def complete_outputs(
        self,
        *,
        req_ids: list[str],
        inter_stage_outputs: list[Any | None] | None,
        sampled_token_ids: list[list[int]] | None,
        perf_chunks: dict[str, tuple[int, int]] | None = None,
        full_payload_token_ranges: dict[str, tuple[int, int]] | None = None,
        full_payload_prefix_cache_keys: dict[str, frozenset[str]] | None = None,
    ) -> int:
        """Commit one deferred output batch, then release its lifecycle holds."""
        send_lock_held = False
        with self._native_output_lock:
            entries, finished_req_ids = self._build_chunk_entries(
                req_ids=req_ids,
                inter_stage_outputs=inter_stage_outputs,
                sampled_token_ids=sampled_token_ids,
                terminal_req_ids=set(),
                perf_chunks=perf_chunks,
                full_payload_token_ranges=full_payload_token_ranges,
                full_payload_prefix_cache_keys=full_payload_prefix_cache_keys,
            )
            # Claim connector ordering before publishing the updated request
            # state. request_terminal() can still register a pending terminal
            # while the enqueue runs, but abort cannot overtake this output.
            if entries:
                self._native_send_lock.acquire()
                send_lock_held = True
        try:
            emitted = self._send_chunk_entries(
                entries,
                send_lock_held=send_lock_held,
            )
        finally:
            if send_lock_held:
                self._native_send_lock.release()
        with self._native_output_lock:
            self._cleanup_finished_entries(finished_req_ids)
            for req_id in dict.fromkeys(req_ids):
                self._release_output_reservation(req_id)
            return emitted + self._emit_ready_terminals()

    def register_receivers(self, handles: list[Any]) -> None:
        for handle in handles:
            if getattr(self, "_native_resumable", False):
                self._chunk_receiver_handles[handle.request_id] = handle
            self.register_chunk_recv(handle)

    def resume_chunk_receivers(self, req_ids: set[str]) -> None:
        handles = []
        with self._lock:
            for req_id in req_ids & self._paused_chunk_receivers:
                self._paused_chunk_receivers.remove(req_id)
                if handle := self._chunk_receiver_handles.get(req_id):
                    ext_id = handle.external_req_id or req_id
                    self._send_side_request_payload.pop(ext_id, None)
                    self._local_stage_payload_cache.pop(req_id, None)
                    handles.append(handle)
        for handle in handles:
            self.register_chunk_recv(handle)

    @classmethod
    def _copy_payload_structure(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: cls._copy_payload_structure(item) for key, item in value.items()}
        if isinstance(value, list):
            return list(value)
        return value

    def _accumulate_payload(self, req_id: str, payload_data: OmniPayload) -> OmniPayload:
        """Accumulate chunk payloads (concat tensors, extend lists)."""
        if req_id not in self._send_side_request_payload:
            self._send_side_request_payload[req_id] = dict(payload_data)
            return cast(OmniPayload, dict(self._send_side_request_payload[req_id]))

        origin = self._send_side_request_payload[req_id]
        merged = dict(origin)
        raw_ok = payload_data.get("meta", {}).get("override_keys", []) if isinstance(payload_data, dict) else []
        override_keys = {tuple(k) if isinstance(k, list) else k for k in raw_ok}

        for key, value in payload_data.items():
            if isinstance(value, dict):
                origin_sub = origin.get(key)
                merged_sub = dict(origin_sub) if isinstance(origin_sub, dict) else {}
                span_handled: set[str] = set()
                if key == "embed" and isinstance(origin_sub, dict):
                    for tk, sk, ek in (("decode", "decode_token_start", "decode_token_end"),):
                        if tk not in value or (key, tk) in override_keys:
                            continue
                        span = merge_tensor_spans(
                            get_tensor_span(origin_sub, tensor_key=tk, start_key=sk, end_key=ek),
                            get_tensor_span(value, tensor_key=tk, start_key=sk, end_key=ek),
                        )
                        if span is None:
                            continue
                        t, s, e = span
                        merged_sub[tk] = t
                        merged_sub[sk] = s
                        merged_sub[ek] = e
                        span_handled |= {tk, sk, ek}
                for qual, qval in value.items():
                    if qual in span_handled:
                        continue
                    if key == "meta":
                        # Per-chunk state (e.g. ``finished``, ``is_segment_finished``), not token rows.
                        merged_sub[qual] = qval
                        continue
                    if (key, qual) in override_keys:
                        merged_sub[qual] = qval
                        continue
                    osv = merged_sub.get(qual)
                    if isinstance(qval, torch.Tensor) and isinstance(osv, torch.Tensor):
                        merged_sub[qual] = torch.cat([osv, qval], dim=0)
                    elif isinstance(qval, list) and isinstance(osv, list):
                        merged_sub[qual] = osv + qval
                    else:
                        merged_sub[qual] = qval
                merged[key] = merged_sub
            else:
                if key in override_keys:
                    merged[key] = value
                    continue
                ov = origin.get(key)
                if isinstance(value, torch.Tensor) and isinstance(ov, torch.Tensor):
                    merged[key] = torch.cat([ov, value], dim=0)
                elif isinstance(value, list) and isinstance(ov, list):
                    merged[key] = ov + value
                else:
                    merged[key] = value

        self._send_side_request_payload[req_id] = merged
        return cast(OmniPayload, dict(merged))

    def pop_local_stage_payload(self, req_id: str) -> Any:
        """Hand one accumulated delta to the model and acknowledge its rows.

        Connector accumulation and ``model_intermediate_buffer`` are separate
        ownership domains. Once decode rows are handed to the model, remove
        them from connector accumulation so the next chunk cannot replay the
        same rows into Talker's ``cached_decode``.
        """
        with self._lock:
            payload = self._local_stage_payload_cache.pop(req_id, None)
            if payload is None:
                return None
            if getattr(self, "_supports_pending_generation", False) and self._async_chunk and self._model_mode != "ar":
                hold = getattr(self, "_pending_generation_recv_hold", None)
                if hold is None:
                    hold = self._pending_generation_recv_hold = set()
                hold.add(req_id)
            delivered = self._copy_payload_structure(payload)
            external_req_id = self._request_ids_mapping.get(req_id, req_id)
            accumulated = self._send_side_request_payload.get(external_req_id)
            if isinstance(accumulated, dict):
                embed = accumulated.get("embed")
                if isinstance(embed, dict):
                    embed.pop("decode", None)
                    embed.pop("decode_projection_keys", None)
                    embed.pop("decode_token_start", None)
                    embed.pop("decode_token_end", None)
                hidden_states = accumulated.get("hidden_states")
                if isinstance(hidden_states, dict):
                    hidden_states.pop("output", None)
                ids = accumulated.get("ids")
                if isinstance(ids, dict):
                    ids.pop("output", None)
            return delivered

    def update_pending_generation_recv_hold(
        self,
        req_ids: Iterable[str],
        pending_req_ids: set[str],
    ) -> None:
        """Hold chunk recv while a multi-step generation request still owns its active chunk."""
        if not (
            getattr(self, "_supports_pending_generation", False)
            and getattr(self, "_async_chunk", False)
            and getattr(self, "_model_mode", None) != "ar"
        ):
            return
        released = False
        with self._lock:
            hold = getattr(self, "_pending_generation_recv_hold", None)
            if hold is None:
                hold = self._pending_generation_recv_hold = set()
            for req_id in req_ids:
                if req_id in pending_req_ids:
                    hold.add(req_id)
                elif req_id in hold:
                    hold.discard(req_id)
                    released = True
        if released:
            work = getattr(self, "_work_available", None)
            if work is not None:
                work.set()

    def emit_chunks(
        self,
        *,
        req_ids: list[str],
        inter_stage_outputs: list[Any | None] | None,
        sampled_token_ids: list[list[int]] | None,
        terminal_req_ids: set[str],
    ) -> int:
        with self._native_output_lock:
            entries, finished_req_ids = self._build_chunk_entries(
                req_ids=req_ids,
                inter_stage_outputs=inter_stage_outputs,
                sampled_token_ids=sampled_token_ids,
                terminal_req_ids=terminal_req_ids,
            )
            emitted = self._send_chunk_entries(entries)
            self._cleanup_finished_entries(finished_req_ids)
            return emitted

    def _build_chunk_entries(
        self,
        *,
        req_ids: list[str],
        inter_stage_outputs: list[Any | None] | None,
        sampled_token_ids: list[list[int]] | None,
        terminal_req_ids: set[str],
        perf_chunks: dict[str, tuple[int, int]] | None = None,
        full_payload_token_ranges: dict[str, tuple[int, int]] | None = None,
        full_payload_prefix_cache_keys: dict[str, frozenset[str]] | None = None,
    ) -> tuple[list[tuple[Any, Any | None]], list[str]]:
        if not getattr(self, "_can_send", True):
            receive_finished_ids = [req_id for req_id in sorted(terminal_req_ids) if req_id in self._native_requests]
            return [], receive_finished_ids
        payload_by_req = {
            req_id: inter_stage_outputs[index]
            for index, req_id in enumerate(req_ids)
            if inter_stage_outputs is not None and index < len(inter_stage_outputs)
        }
        sampled_by_req = {
            req_id: sampled_token_ids[index]
            for index, req_id in enumerate(req_ids)
            if sampled_token_ids is not None and index < len(sampled_token_ids)
        }
        entries: list[tuple[Any, Any | None]] = []
        finished_req_ids: list[str] = []
        builder = getattr(self, "_custom_process_func", None)
        token_only_producer = bool(getattr(builder, "_requires_full_token_history", False))
        defer = getattr(builder, "_defer_frame", None)
        for req_id in dict.fromkeys([*req_ids, *sorted(terminal_req_ids)]):
            state = self._native_requests.get(req_id)
            if state is None:
                continue
            state.finished = req_id in terminal_req_ids
            with self._state_lock():
                skip_send = state.skip_chunk_send
            if skip_send:
                if state.finished:
                    finished_req_ids.append(req_id)
                continue
            # Native transport runs ahead of scheduler consumption. Its
            # terminal notification fences resource cleanup, not the sampled
            # token boundary: a later in-flight frame must not reach the codec.
            sampled = sampled_by_req.get(req_id, [])
            if state.output_stopped:
                payload = None
                sampled = []
            else:
                previous_count = len(state.output_token_ids)
                state.accept_tokens(sampled)
                sampled = sampled[: len(state.output_token_ids) - previous_count]
                payload = payload_by_req.get(req_id)
            if not self._async_chunk:
                # Full-payload consumers execute once, after the producer has
                # finished. Accumulate flat outputs via concat/replace and
                # retain the final token history for codec-row cropping.
                if isinstance(payload, dict):
                    token_range = None if full_payload_token_ranges is None else full_payload_token_ranges.get(req_id)
                    cache_keys = (
                        frozenset()
                        if full_payload_prefix_cache_keys is None
                        else full_payload_prefix_cache_keys.get(req_id, frozenset())
                    )
                    self.accumulate_full_payload_output(
                        req_id,
                        flatten_payload(payload),
                        state,
                        token_range=token_range,
                        prefix_cache_keys=cache_keys,
                    )
                if not state.finished:
                    continue
                accumulated = self._pending_full_payload_send.pop(req_id, None)
                self._drop_full_payload_token_end(req_id)
                payload = self._materialize_full_payload_entry(accumulated)[0] if accumulated is not None else None
            if self._async_chunk and isinstance(payload, dict):
                if (
                    defer is not None
                    and not state.finished
                    and not state.resumable
                    and not perf_chunks
                    and not self._native_send_lock.locked()
                    and defer(self, state.external_req_id, payload)
                ):
                    continue
                payload = unflatten_payload(payload)
            if payload is None and not state.finished and not token_only_producer:
                continue
            include_token_history = bool(
                token_only_producer
                or not self._async_chunk
                or state.resumable
                or self._put_req_chunk.get(state.external_req_id, 0) == 0
            )
            snapshot = state.snapshot(
                include_token_history=include_token_history,
                sampled_token_ids=sampled if not state.finished else None,
                perf_chunk=(perf_chunks or {}).get(req_id),
            )
            if req_id in getattr(self, "_uncommitted_payloads", ()):
                snapshot.is_segment_finished = False
            entries.append((snapshot, payload))
            if state.finished:
                finished_req_ids.append(req_id)
        return entries, finished_req_ids

    def _send_chunk_entries(
        self,
        entries: list[tuple[Any, Any | None]],
        *,
        send_lock_held: bool = False,
    ) -> int:
        if not entries:
            return 0
        context: AbstractContextManager
        if send_lock_held:
            context = nullcontext()
        else:
            context = self._native_send_lock
        with context:
            # Recheck permanent send failures after acquiring send ordering:
            # an abort/terminal/commit caller may have built snapshots while a
            # prior complete_outputs() still held _native_send_lock and before
            # it marked a request failed under _native_state_lock.
            with self._state_lock():
                failed_ids = self._failed_send_req_ids()
                failed_snapshot = frozenset(failed_ids) if failed_ids else None
            if failed_snapshot:
                entries = [
                    (request, payload)
                    for request, payload in entries
                    if (getattr(request, "request_id", None) or getattr(request, "req_id", None)) not in failed_snapshot
                ]
                if not entries:
                    return 0
            return self.send_chunks(entries, propagate_errors=True, wait_for_delivery=True)

    def _cleanup_finished_entries(self, finished_req_ids: list[str]) -> None:
        for req_id in finished_req_ids:
            with self._state_lock():
                state = self._native_requests.pop(req_id, None)
                self._failed_send_req_ids().discard(req_id)
            self._uncommitted_payloads.pop(req_id, None)
            getattr(self, "_uncommitted_perf_chunks", {}).pop(req_id, None)
            self._paused_chunk_receivers.discard(req_id)
            self._chunk_receiver_handles.pop(req_id, None)
            self.cleanup_finished_request(req_id)
            if state is not None:
                self._pending_streaming_prefills.pop(state.external_req_id, None)
            if state is not None and state.external_req_id in self._deferred_shm_releases:
                self._deferred_shm_releases.discard(state.external_req_id)
                self._unlink_unconsumed(state.external_req_id)

    def _unlink_unconsumed(self, external_req_id: str) -> int:
        connector = getattr(self, "_omni_connector", None)
        if not isinstance(connector, SharedMemoryConnector):
            return 0
        return connector.cleanup_prefix(f"{external_req_id}_{self._stage_id}_")

    def release_shm_resources(self, request_ids: list[str]) -> int:
        """Unlink segments these requests left unconsumed; return the count.

        Safe only once every stage has finished with the request: a consumer
        that stopped early (or never ran, e.g. a text-only request's Talker)
        never unlinks what this stage put. The orchestrator drives this, and
        can do so before this stage's terminal put lands, so a request still
        live here is reclaimed when its terminal delivery is cleaned up.
        """
        if not isinstance(getattr(self, "_omni_connector", None), SharedMemoryConnector):
            return 0
        reclaimed = 0
        with self._native_output_lock:
            live = {state.external_req_id for state in self._native_requests.values()}
            for request_id in request_ids:
                state = self._native_requests.get(request_id)
                external_req_id = (
                    state.external_req_id
                    if state is not None
                    else self._request_ids_mapping.get(request_id, request_id)
                )
                if external_req_id in live:
                    self._deferred_shm_releases.add(external_req_id)
                else:
                    reclaimed += self._unlink_unconsumed(external_req_id)
        return reclaimed

    def shutdown_omni_connectors(self) -> None:
        """Bound MRv2 shutdown even if a connector call cannot be cancelled.

        Connector ``close()`` runs concurrently with the I/O threads so a
        backend that supports cancellation can release a blocked ``put()``.
        Backends that do not support it are quarantined and left only on
        daemon threads after the bounded deadline.
        """
        timeout_s = self._delivery_manager.shutdown_timeout_s
        deadline = time.monotonic() + timeout_s
        self._delivery_manager.shutdown(RuntimeError("MRv2 connector shutdown"))
        self._stop_event.set()
        self._work_available.set()
        self._save_work_available.set()

        close_errors: list[BaseException] = []
        connector = getattr(self, "_omni_connector", None)

        def close_connector() -> None:
            if connector is None:
                return
            try:
                connector.close()
            except BaseException as error:
                close_errors.append(error)

        close_thread = threading.Thread(
            target=close_connector,
            name=f"omni-native-connector-close-{getattr(self, '_stage_id', 'unknown')}",
            daemon=True,
        )
        close_thread.start()

        live_threads: list[str] = []
        for name, thread in (
            ("recv", getattr(self, "_recv_thread", None)),
            ("save", getattr(self, "_save_thread", None)),
            ("connector-close", close_thread),
        ):
            if thread is None:
                continue
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                live_threads.append(name)

        if close_errors:
            raise RuntimeError("MRv2 connector close failed") from close_errors[0]
        if live_threads:
            raise RuntimeError(
                f"MRv2 connector shutdown exceeded {timeout_s:.3f}s; blocked thread(s): {', '.join(live_threads)}"
            )

    def close(self) -> None:
        error: BaseException | None = None
        try:
            self.drain_outputs()
        except BaseException as exc:
            error = exc
        finally:
            self._delivery_manager.shutdown(error or RuntimeError("MRv2 data plane close"))
            try:
                self._stop_output_worker()
            except BaseException as exc:
                if error is None:
                    error = exc
            try:
                self.shutdown_omni_connectors()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error
