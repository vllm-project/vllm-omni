# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in, worker-local timing of MiniCPM-o duplex input steps."""

import json
import math
from collections import Counter, deque
from functools import wraps

from vllm.logger import init_logger

from vllm_omni.core.sched.duplex_stage_work import perf_chunk_from_buffer
from vllm_omni.worker.warmup import is_warmup_request

logger = init_logger(__name__)


def _union(intervals):
    end = -math.inf
    total = 0.0
    for a, b in sorted(intervals):
        if not (math.isfinite(a) and math.isfinite(b) and a <= b):
            raise ValueError("Invalid device interval")
        total += max(0.0, b - max(end, a))
        end = max(end, b)
    return total


def _durations(spans):
    # Events may be on different streams. Pairwise durations alone lose overlap.
    origin = spans[0][1]
    intervals = [(name, origin.elapsed_time(start), origin.elapsed_time(stop)) for name, start, stop in spans]
    durations = {}
    for name in ("audio", "vision", "prefill", "decode", "mixed"):
        parts = [(a, b) for phase, a, b in intervals if phase == name]
        durations[name] = _union(parts) if parts else None
    audio, vision = durations["audio"], durations["vision"]
    overlap = None
    if audio is not None and vision is not None:
        both = _union((a, b) for phase, a, b in intervals if phase in ("audio", "vision"))
        overlap = max(0.0, audio + vision - both)
    durations["encoder_overlap"] = overlap
    durations["measured_union"] = _union((a, b) for _, a, b in intervals)
    return durations


def timed_encoder(phase, fn):
    """Measure at the actual encoder entry, inside any side-stream context."""

    @wraps(fn)
    def run(self, *args, **kwargs):
        timer = getattr(self, "duplex_input_timing", None)
        if timer is None:
            return fn(self, *args, **kwargs)
        start = timer.mark()
        result = fn(self, *args, **kwargs)
        timer.stop(phase, start)
        return result

    return run


class InputTiming:
    """One active runner step. Defer reads until all its device events are ready."""

    def __init__(self, event_factory, capacity=128):
        self.event_factory = event_factory
        self.capacity = capacity
        self.pending = deque()
        self.counts = Counter()
        self.spans = None

    def begin(self, batch, model_state):
        self._discard_incomplete()
        self.poll()
        # Kernel warmup can use real (non-dummy) runner steps before admission.
        if batch.req_ids and all(is_warmup_request(rid) for rid in batch.req_ids):
            return
        self.counts["offered"] += 1
        if len(self.pending) >= self.capacity:
            self.counts["overflow"] += 1
            return
        self.spans = []
        try:
            # Read the envelope before preprocess writes back or reuses the slot.
            buffers = model_state.intermediate_buffer.buffers
            self.members = []
            for i, rid in enumerate(batch.req_ids):
                buf = buffers[int(batch.idx_mapping_np[i])]
                info = buf.get("duplex") or {}
                if buf.get("req_id") != rid:
                    info = {}
                self.members.append(
                    dict(
                        session_id=info.get("session_id"),
                        epoch=info.get("epoch"),
                        chunk_seq=info.get("seq"),
                        perf_chunk=perf_chunk_from_buffer(buf) if info else None,
                        prefill=bool(batch.is_prefilling_np[i]),
                        tokens=int(batch.num_scheduled_tokens[i]),
                    )
                )
            if not self.members or len(self.members) != batch.num_reqs:
                self._discard_incomplete()
        except Exception:
            self._discard_incomplete()

    def _discard_incomplete(self):
        if self.spans is not None:
            self.counts["incomplete"] += 1
            self.spans = None

    def mark(self):
        if self.spans is not None:
            try:
                event = self.event_factory(enable_timing=True)
                event.record()
                return event
            except Exception:
                self._discard_incomplete()
        return None

    def stop(self, phase, start):
        if start is not None and (end := self.mark()) is not None:
            self.spans.append((phase, start, end))

    def finish(self, start, model):
        if start is None:
            return
        end = self.mark()
        if end is None:
            return
        try:
            sessions = model._minicpmo45_duplex_data_plane_helper.sessions
            rows = self.members
            for row in rows:
                state = sessions.get(row["session_id"])
                identity = (row["epoch"], row["chunk_seq"])
                if None in identity or getattr(state, "prepared_append_identity", None) != identity:
                    self.counts["unmatched_rows"] += 1
                    row.update(epoch=None, chunk_seq=None, perf_chunk=None)
            n = sum(row["prefill"] for row in rows)
            phase = "decode" if not n else "prefill" if n == len(rows) else "mixed"
            self.spans.append((phase, start, end))
            self.pending.append((self.counts["offered"], rows, self.spans))
            self.spans = None
        except Exception:
            self._discard_incomplete()

    def poll(self, *, drain=False):
        while self.pending:
            step, rows, spans = self.pending[0]
            try:
                for _, start, end in spans:
                    if drain:
                        start.synchronize()
                        end.synchronize()
                    elif not end.query() or not start.query():
                        return
                result = dict(step=step, members=rows, ms=_durations(spans))
                logger.info("DuplexInputTiming %s", json.dumps(result, allow_nan=False))
            except Exception:
                self.counts["failed"] += 1
            else:
                self.counts["reported"] += 1
            self.pending.popleft()

    def close(self):
        self._discard_incomplete()
        self.poll(drain=True)
        try:
            logger.info("DuplexInputTimingSummary %s", json.dumps(self.counts))
        except Exception:
            self.counts["summary_failed"] += 1
