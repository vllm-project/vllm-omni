# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-step working spans of duplex chunks in a stage engine process (RFC #8325).

A duplex append whose envelope carries ``duplex.perf_chunk = [epoch, seq]`` is
measured: every engine step that includes the request records one host-side span,
from ``schedule()`` returning the batch to ``update_from_output()`` finishing it,
tagged with the chunk the request was working on. In-process input hooks can
also report earlier work consumed by that step. The spans ride back to the API
process on ``OmniEngineCoreOutput.stage_work`` as ``[epoch, seq, start_ns,
duration_ns]`` rows, the producing step's chunk last. Scheduled token counts
for returned runner rows travel separately so merging spans or including
prefetch intervals cannot change the counts. Requests without a chunk id
are never touched. Until a stage first sees a chunk id, each step checks only
its newly scheduled requests, so collection costs one short loop when it is off.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Container, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.request import Request

PERF_CHUNK_KEY = "perf_chunk"
# Set on a stage Request when an update or a connector payload names its chunk.
_REQUEST_CHUNK_ATTR = "_omni_duplex_perf_chunk"
_REQUEST_SPANS_ATTR = "_omni_duplex_stage_work"
_REQUEST_TOKENS_ATTR = "_omni_duplex_pending_tokens"
_INPUT_WORK_KEY = "_omni_duplex_input_work"
# Steps whose update never arrives (engine reset) must not grow the table forever.
_MAX_IN_FLIGHT_STEPS = 64
# Set once an update or connector payload in this process carries a chunk id.
_perf_chunk_seen = False


def parse_perf_chunk(value: object) -> tuple[int, int] | None:
    """Return ``(epoch, seq)`` from a ``perf_chunk`` value, or None."""
    if not isinstance(value, list | tuple) or len(value) != 2:
        return None
    epoch, seq = value
    if isinstance(epoch, bool) or isinstance(seq, bool):
        return None
    try:
        return int(epoch), int(seq)
    except (TypeError, ValueError):
        return None


def perf_chunk_from_buffer(buffer: object) -> tuple[int, int] | None:
    """Read the chunk id from a ``model_intermediate_buffer`` duplex envelope or connector meta."""
    if not isinstance(buffer, Mapping):
        return None
    duplex = buffer.get("duplex")
    chunk = parse_perf_chunk(duplex.get(PERF_CHUNK_KEY)) if isinstance(duplex, Mapping) else None
    if chunk is not None:
        return chunk
    meta = buffer.get("meta")
    return parse_perf_chunk(meta.get("duplex_perf_chunk")) if isinstance(meta, Mapping) else None


@dataclass
class DuplexInputWork:
    chunk: tuple[int, int]
    spans: set[tuple[int, int]] = field(default_factory=set)


def duplex_input_work(buffer: dict) -> DuplexInputWork | None:
    """Collect local prefetch intervals (start, end) on this measured append only.

    The in-process input hooks run before admission. Keep the spans with the
    queued update so dropped appends cannot leave work on a reused request.
    """
    chunk = perf_chunk_from_buffer(buffer)
    if chunk is None:
        return None
    work = buffer.get(_INPUT_WORK_KEY)
    if not isinstance(work, DuplexInputWork) or work.chunk != chunk:
        buffer[_INPUT_WORK_KEY] = work = DuplexInputWork(chunk)
    return work


def set_request_perf_chunk(request: Request, chunk: tuple[int, int] | None) -> None:
    """Record the chunk an update or payload hands to ``request``; None keeps the previous one."""
    global _perf_chunk_seen
    if chunk is not None:
        setattr(request, _REQUEST_CHUNK_ATTR, chunk)
        _perf_chunk_seen = True


def request_perf_chunk(request: Request) -> tuple[int, int] | None:
    """The chunk ``request`` currently works on, or None when it is not measured."""
    chunk = getattr(request, _REQUEST_CHUNK_ATTR, None)
    if isinstance(chunk, tuple):
        return chunk
    return perf_chunk_from_buffer(getattr(request, "model_intermediate_buffer", None))


@dataclass(slots=True)
class _StepEntry:
    request: Request
    chunk: tuple[int, int]
    input_work: DuplexInputWork | None
    scheduled_tokens: int


class DuplexStageWorkRecorder:
    """Times scheduler steps for measured duplex requests and attaches the spans to outputs."""

    def __init__(self, clock: Callable[[], int] = time.monotonic_ns) -> None:
        self._clock = clock
        self._active = False
        self._in_flight: dict[int, tuple[int, dict[str, _StepEntry]]] = {}
        self._report_id = 0

    def step_begin(self, scheduler_output: SchedulerOutput, requests: Mapping[str, Request]) -> None:
        if not self._active:
            # Fast path while stats are off: a measured request first shows up as
            # a new request whose envelope has a chunk id, or through an update.
            new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or ()
            if not _perf_chunk_seen and not any(
                (request := requests.get(data.req_id)) is not None and request_perf_chunk(request) is not None
                for data in new_reqs
            ):
                return
            self._active = True
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        entries = {}
        for req_id, count in scheduled.items():
            request = requests.get(req_id)
            if request is None:
                continue
            chunk = request_perf_chunk(request)
            if chunk is not None:
                buffer = getattr(request, "model_intermediate_buffer", None)
                work = buffer.pop(_INPUT_WORK_KEY, None) if isinstance(buffer, dict) else None
                entries[req_id] = _StepEntry(request, chunk, work, int(count))
        if not entries:
            return
        if len(self._in_flight) >= _MAX_IN_FLIGHT_STEPS:
            self._in_flight.pop(next(iter(self._in_flight)))
        self._in_flight[id(scheduler_output)] = (self._clock(), entries)

    def step_end(
        self,
        scheduler_output: SchedulerOutput,
        engine_core_outputs: Mapping[int, EngineCoreOutputs],
        returned_req_ids: Container[str] = (),
        failed_kv_load_req_ids: Container[str] = (),
    ) -> None:
        record = self._in_flight.pop(id(scheduler_output), None)
        if record is None:
            return
        begin_ns, entries = record
        end_ns = self._clock()
        self._report_id += 1
        for req_id, entry in entries.items():
            request, chunk, work = entry.request, entry.chunk, entry.input_work
            if isinstance(work, DuplexInputWork) and work.chunk == chunk:
                for start, end in sorted(work.spans):
                    if start < begin_ns:
                        _add_span(request, chunk, start, min(end, begin_ns))
            _add_span(request, chunk, begin_ns, end_ns)
            # Count a returned row even if its sample was discarded (stale
            # frame or rejected drafts). KV load failures may have no forward.
            if req_id in returned_req_ids and req_id not in failed_kv_load_req_ids:
                pending = getattr(request, _REQUEST_TOKENS_ATTR, None)
                if pending is None:
                    pending = {}
                    setattr(request, _REQUEST_TOKENS_ATTR, pending)
                pending[chunk] = pending.get(chunk, 0) + entry.scheduled_tokens
        for client_outputs in engine_core_outputs.values():
            for output in getattr(client_outputs, "outputs", ()):
                source = entries.get(output.request_id)
                if source is None or not hasattr(output, "stage_work"):
                    continue
                request = source.request
                spans = getattr(request, _REQUEST_SPANS_ATTR, None)
                if not spans:
                    continue
                output.stage_work = spans
                setattr(request, _REQUEST_SPANS_ATTR, [])
                pending = getattr(request, _REQUEST_TOKENS_ATTR, None)
                if pending:
                    output.stage_work_tokens = (
                        self._report_id,
                        [(epoch, seq, n) for (epoch, seq), n in pending.items()],
                    )
                    pending.clear()

    def step_chunk(self, scheduler_output: SchedulerOutput, req_id: str) -> tuple[int, int] | None:
        """The chunk ``req_id`` worked on in this step, fixed at ``schedule()``.

        ``update_from_output`` can apply a queued update before the step's output
        is saved for the next stage; this is the chunk that output belongs to.
        """
        record = self._in_flight.get(id(scheduler_output))
        entry = record[1].get(req_id) if record is not None else None
        return entry.chunk if entry is not None else None


def _add_span(request: Request, chunk: tuple[int, int], begin_ns: int, end_ns: int) -> None:
    """Append one step span; touching or overlapping spans of the same chunk coalesce."""
    spans: list[list[int]] | None = getattr(request, _REQUEST_SPANS_ATTR, None)
    if spans is None:
        spans = []
        setattr(request, _REQUEST_SPANS_ATTR, spans)
    if spans:
        last = spans[-1]
        if (last[0], last[1]) == chunk and begin_ns <= last[2] + last[3]:
            last[3] = max(last[3], end_ns - last[2])
            return
    spans.append([chunk[0], chunk[1], begin_ns, max(0, end_ns - begin_ns)])


def stage_work_rows(rows: Iterable[object] | None) -> list[tuple[int, int, int, int]]:
    """Validate ``OmniEngineCoreOutput.stage_work`` rows on the receiving side."""
    result: list[tuple[int, int, int, int]] = []
    for row in rows or ():
        if isinstance(row, list | tuple) and len(row) == 4:
            try:
                epoch, seq, start_ns, duration_ns = (int(value) for value in row)
            except (TypeError, ValueError):
                continue
            result.append((epoch, seq, start_ns, duration_ns))
    return result
